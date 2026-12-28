import asyncio
import importlib.util
import logging
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock


def _dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _load_inference_api():
    vlmeval = types.ModuleType('vlmeval')
    vlmeval.__path__ = ['vlmeval']

    smp = types.ModuleType('vlmeval.smp')
    smp.dump = _dump
    smp.get_logger = lambda name: logging.getLogger(name)
    smp.load = _load
    smp.load_prediction_file = _load
    smp.upsert_dataset_status = lambda *args, **kwargs: None

    smp_log = types.ModuleType('vlmeval.smp.log')
    smp_log.setup_subprocess_logger = lambda *args, **kwargs: None

    utils = types.ModuleType('vlmeval.utils')
    utils.__path__ = ['vlmeval/utils']

    modules = {
        'vlmeval': vlmeval,
        'vlmeval.smp': smp,
        'vlmeval.smp.log': smp_log,
        'vlmeval.utils': utils,
    }
    with mock.patch.dict(sys.modules, modules):
        mp_spec = importlib.util.spec_from_file_location(
            'vlmeval.utils.mp_util',
            'vlmeval/utils/mp_util.py',
        )
        mp_util = importlib.util.module_from_spec(mp_spec)
        sys.modules['vlmeval.utils.mp_util'] = mp_util
        mp_spec.loader.exec_module(mp_util)

        spec = importlib.util.spec_from_file_location(
            'vlmeval.inference_api',
            'vlmeval/inference_api.py',
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules['vlmeval.inference_api'] = module
        spec.loader.exec_module(module)
        sys.modules.pop('vlmeval.inference_api', None)
        sys.modules.pop('vlmeval.utils.mp_util', None)
        return module


def _exit_abruptly():
    os._exit(1)


class FakePromptDataset:

    def build_prompt(self, index, video_llm=False):
        return {'index': index, 'video_llm': video_llm}


class FakeEvalDataset:
    dataset_name = 'FakeEval'
    data = [0]

    def evaluate(self, result_file, **judge_kwargs):
        return {'result_file': result_file, 'judge_kwargs': judge_kwargs}


class FakeCrashEvalDataset:
    dataset_name = 'CrashEval'
    data = [0]

    def evaluate(self, result_file, **judge_kwargs):
        os._exit(1)


class TestInferenceApiProcessHelpers(unittest.TestCase):

    def test_worker_error_finishes_pipeline_and_preserves_successful_samples(self):
        api = _load_inference_api()
        for run_eval in (True, False):
            with self.subTest(run_eval=run_eval), tempfile.TemporaryDirectory() as tmpdir:
                dataset = mock.MagicMock()
                dataset.data = api.pd.DataFrame({'index': [10, 20]})
                dataset.__len__.return_value = 2
                dataset.__getitem__.side_effect = [{'index': 10}, {'index': 20}]
                dataset.build_prompt.side_effect = lambda item: str(item['index'])
                model = mock.Mock(spec=['generate'])
                model.generate.side_effect = [ValueError('request failed'), 'ok']
                cfg = api.DatasetConfig(
                    dataset_name='Fake',
                    dataset_obj=dataset,
                    model_name='mock',
                    model_obj=model,
                    work_dir=tmpdir,
                    result_file=str(Path(tmpdir) / 'pred.pkl'),
                    judge_kwargs={},
                )
                pipeline = api.APIEvalPipeline([cfg], concurrency=1, run_eval=run_eval, debug=True)
                with mock.patch.object(api, 'upsert_dataset_status') as update:
                    asyncio.run(asyncio.wait_for(pipeline.run(), timeout=5))

                self.assertEqual(cfg.eval_status, api.EvalStatus.Error)
                self.assertEqual(cfg.processed, 1)
                self.assertEqual(_load(pipeline._get_checkpoint_file('Fake')), {'20': 'ok'})
                self.assertFalse(Path(cfg.result_file).exists())
                dataset.evaluate.assert_not_called()
                status = update.call_args.kwargs
                self.assertEqual(status['status'], 'done')
                self.assertEqual(status['skip_reason'], 'inference_error')
                self.assertIn('10', status['error_message'])

    def test_async_wait_process_observes_abrupt_exit(self):
        inference_api = _load_inference_api()
        process = mp.Process(target=_exit_abruptly)
        process.start()

        try:
            exitcode = asyncio.run(
                inference_api.async_wait_process(process, poll_interval=0.01)
            )
            self.assertEqual(exitcode, 1)
        finally:
            inference_api.terminate_processes([process])

    def test_async_recv_process_message_raises_when_process_exits(self):
        inference_api = _load_inference_api()
        parent_conn, child_conn = mp.Pipe(duplex=True)
        process = mp.Process(target=_exit_abruptly)
        process.start()
        child_conn.close()

        try:
            with self.assertRaisesRegex(RuntimeError, 'exited unexpectedly'):
                asyncio.run(
                    inference_api.async_recv_process_message(
                        parent_conn,
                        process,
                        'test process',
                        poll_interval=0.01,
                    )
                )
        finally:
            parent_conn.close()
            inference_api.terminate_processes([process])

    def test_prompt_process_builds_prompt_and_exits(self):
        inference_api = _load_inference_api()
        parent_conn, child_conn = mp.Pipe(duplex=True)
        process = mp.Process(
            target=inference_api._prompt_subprocess_target,
            args=(FakePromptDataset(), True, child_conn, parent_conn),
        )
        process.start()
        child_conn.close()

        try:
            parent_conn.send(7)
            reply = asyncio.run(
                inference_api.async_recv_process_message(
                    parent_conn,
                    process,
                    'prompt process',
                    poll_interval=0.01,
                )
            )
            self.assertEqual(reply, {
                'success': True,
                'result': {'index': 7, 'video_llm': True},
                'error': None,
            })

            parent_conn.send(None)
            process.join(timeout=5)
            self.assertEqual(process.exitcode, 0)
        finally:
            parent_conn.close()
            inference_api.terminate_processes([process])

    def test_eval_process_sends_result(self):
        inference_api = _load_inference_api()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            log_file = tmpdir / 'eval.log'
            parent_conn, child_conn = mp.Pipe(duplex=False)
            process = mp.Process(
                target=inference_api._eval_process_entry,
                args=(
                    FakeEvalDataset(),
                    'pred.pkl',
                    {'judge': 'mock'},
                    str(log_file),
                    child_conn,
                    parent_conn,
                ),
            )
            process.start()
            child_conn.close()

            try:
                eval_result = asyncio.run(
                    inference_api.async_recv_process_message(
                        parent_conn,
                        process,
                        'eval process',
                        poll_interval=0.01,
                    )
                )
                asyncio.run(
                    inference_api.async_wait_process(process, poll_interval=0.01)
                )
                self.assertEqual(process.exitcode, 0)
                self.assertEqual(eval_result, {
                    'success': True,
                    'result': {
                        'result_file': 'pred.pkl',
                        'judge_kwargs': {'judge': 'mock'},
                    },
                    'error': None,
                })
            finally:
                parent_conn.close()
                inference_api.terminate_processes([process])

    def test_run_eval_in_subprocess_handles_abrupt_exit(self):
        inference_api = _load_inference_api()

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = inference_api.DatasetConfig(
                dataset_name='CrashEval',
                dataset_obj=FakeCrashEvalDataset(),
                model_name='mock',
                model_obj=None,
                work_dir=tmpdir,
                result_file='pred.pkl',
                judge_kwargs={},
            )
            pipeline = inference_api.APIEvalPipeline([cfg], concurrency=1)

            try:
                log_file = str(Path(tmpdir) / 'eval.log')
                logging.disable(logging.CRITICAL)
                asyncio.run(pipeline._run_eval_in_subprocess('CrashEval', log_file))

                self.assertEqual(cfg.eval_status, inference_api.EvalStatus.Error)
                self.assertEqual(pipeline.eval_processes, {})
            finally:
                logging.disable(logging.NOTSET)
                pipeline._shutdown_executors()


def _load_track_progress_rich():
    # `_load_inference_api` drops mp_util from sys.modules, so reach it through a function it imported.
    return _load_inference_api().terminate_processes.__globals__['track_progress_rich']


class TestTrackProgressRich(unittest.TestCase):

    def setUp(self):
        self.track = _load_track_progress_rich()
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.save = str(Path(tmpdir.name) / 'cache.pkl')
        self.called = []

    def judge(self, i):
        self.called.append(i)
        if i == 0:
            time.sleep(0.05)
            raise ValueError('no rating')
        time.sleep(0.3)
        return f'answer {i}'

    def test_error_keeps_running_calls_and_cancels_queued_ones(self):
        _dump({'old': 'kept'}, self.save)
        with self.assertRaisesRegex(ValueError, 'no rating'):
            self.track(self.judge, list(range(20)), nproc=4, save=self.save, keys=list(range(20)))

        self.assertLess(len(self.called), 10)
        expected = {i: f'answer {i}' for i in self.called if i != 0}
        self.assertEqual(_load(self.save), {'old': 'kept', **expected})

    def test_error_without_save_file_cancels_queued_calls(self):
        with self.assertRaisesRegex(ValueError, 'no rating'):
            self.track(self.judge, list(range(20)), nproc=4)
        self.assertLess(len(self.called), 10)

    def test_interrupt_during_any_save_leaves_a_complete_file(self):
        # Saves: 1 creates the file, 2-4 follow the results, 5 runs after the loop.
        for interrupt_at in range(2, 6):
            with self.subTest(interrupt_at=interrupt_at):
                Path(self.save).unlink(missing_ok=True)
                saves = []

                def interrupted_dump(data, path):
                    saves.append(path)
                    if len(saves) == interrupt_at:
                        Path(path).write_bytes(b'')
                        raise KeyboardInterrupt
                    _dump(data, path)

                with self.assertRaises(KeyboardInterrupt):
                    self.track(str, [1, 2, 3], nproc=3, save=self.save, keys=[1, 2, 3], save_func=interrupted_dump)
                self.assertLessEqual(_load(self.save).items(), {1: '1', 2: '2', 3: '3'}.items())
                self.assertGreaterEqual(len(_load(self.save)), min(interrupt_at - 2, 3))
                self.assertEqual(os.listdir(Path(self.save).parent), ['cache.pkl'])

    def test_repeated_interrupts_leave_the_last_complete_file(self):
        _dump({'old': 'kept'}, self.save)

        def interrupted_dump(data, path):
            Path(path).write_bytes(b'')
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.track(str, [1, 2], nproc=2, save=self.save, keys=[1, 2], save_func=interrupted_dump)
        self.assertEqual(_load(self.save), {'old': 'kept'})
        self.assertEqual(os.listdir(Path(self.save).parent), ['cache.pkl'])

    def test_unpicklable_result_does_not_break_the_file(self):
        _dump({'old': 'kept'}, self.save)

        def judge(i):
            if i == 0:
                time.sleep(0.05)
                raise ValueError('no rating')
            time.sleep(0.2)
            return threading.Lock()

        with self.assertRaisesRegex(ValueError, 'no rating'):
            self.track(judge, [0, 1], nproc=2, save=self.save, keys=[0, 1])
        self.assertEqual(_load(self.save), {'old': 'kept'})
        self.assertEqual(os.listdir(Path(self.save).parent), ['cache.pkl'])

    def test_save_keeps_file_permissions(self):
        _dump({}, self.save)
        for mode in (0o600, 0o640):
            with self.subTest(mode=oct(mode)):
                os.chmod(self.save, mode)
                self.track(str, [1], save=self.save, keys=[1])
                self.assertEqual(os.stat(self.save).st_mode & 0o777, mode)

    def test_save_func_fallback_file_is_kept(self):

        def fallback_dump(data, path):
            _dump(data, str(Path(path).with_suffix('.pkl')))

        save = str(Path(self.save).with_suffix('.json'))
        Path(save).write_bytes(pickle.dumps({}))
        self.track(str, [1], save=save, keys=[1], save_func=fallback_dump)
        self.assertEqual(_load(self.save), {1: '1'})

    def test_failed_save_during_cleanup_does_not_hide_the_error(self):

        def broken_dump(data, path):
            if data:
                raise OSError('disk full')
            _dump(data, path)

        with self.assertRaisesRegex(ValueError, 'no rating'):
            self.track(self.judge, [0, 1], nproc=2, save=self.save, keys=[0, 1], save_func=broken_dump)

    def test_success_returns_results_in_task_order(self):

        def judge(i):
            time.sleep(0.05 * (3 - i))
            return i * 10

        self.assertEqual(self.track(judge, [0, 1, 2], nproc=3, save=self.save, keys=['a', 'b', 'c']), [0, 10, 20])
        self.assertEqual(_load(self.save), {'a': 0, 'b': 10, 'c': 20})


@unittest.skipUnless(os.path.exists('/dev/full'), 'needs /dev/full')
class TestDumpFullDisk(unittest.TestCase):

    def setUp(self):
        vlmeval = types.ModuleType('vlmeval')
        vlmeval.__path__ = ['vlmeval']
        with mock.patch.dict(sys.modules, {'vlmeval': vlmeval}):
            self.dump = importlib.import_module('vlmeval.smp.file').dump
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.folder = Path(tmpdir.name)

    def test_pkl_raises(self):
        path = self.folder / 'cache.pkl'
        path.symlink_to('/dev/full')
        with self.assertRaises(OSError):
            self.dump({'a': 1}, str(path))

    def test_json_falls_back_to_pkl(self):
        path = self.folder / 'cache.json'
        path.symlink_to('/dev/full')
        self.dump({'a': 1}, str(path))
        self.assertEqual(_load(self.folder / 'cache.pkl'), {'a': 1})


if __name__ == '__main__':
    unittest.main()
