import multiprocessing
import os
import queue
import random
import signal
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torch.utils.data._utils import worker as worker_py
from torch.utils.data._utils.collate import default_collate
from torch.utils.data.dataloader import _DatasetKind, _MultiProcessingDataLoaderIter
from torch._utils import ExceptionWrapper

SLOW_INDEX_ON_WORKER_1 = 2


class PidDataset(Dataset):
    def __init__(self, fail_at=None):
        self.data = torch.arange(10)
        self.fail_at = fail_at

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        if i == self.fail_at:
            raise ValueError(f"bad index {i}")
        info = get_worker_info()
        if info.id == 1 and i == SLOW_INDEX_ON_WORKER_1:
            time.sleep(1.5)
        return self.data[i : i + 1], os.getpid(), info.id


def main():
    main_pid = os.getpid()
    loader = DataLoader(PidDataset(), batch_size=2, num_workers=2)
    batches = list(loader)
    assert [b[0].flatten().tolist() for b in batches] == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    assert [b[2][0].item() for b in batches] == [0, 1, 0, 1, 0]
    assert all(b[1][0].item() != main_pid for b in batches)

    # 따라가기: DataLoader._get_iterator
    it = loader._get_iterator()
    # 따라가기: _MultiProcessingDataLoaderIter
    assert type(it) is _MultiProcessingDataLoaderIter
    # 따라가기: _MultiProcessingDataLoaderIter._worker_result_queue
    assert it._data_queue is it._worker_result_queue
    # 따라가기: _MultiProcessingDataLoaderIter._index_queues
    assert len(it._index_queues) == it._num_workers == 2
    # 따라가기: _MultiProcessingDataLoaderIter._workers
    worker_pids = {w.pid for w in it._workers}
    assert len(worker_pids) == 2 and main_pid not in worker_pids and all(w.is_alive() for w in it._workers)
    # 따라가기: _MultiProcessingDataLoaderIter._prefetch_factor
    assert it._send_idx == it._prefetch_factor * it._num_workers == 4 and it._rcvd_idx == 0
    # 따라가기: _MultiProcessingDataLoaderIter._task_info
    assert it._task_info == {0: (0,), 1: (1,), 2: (0,), 3: (1,)} and it._tasks_outstanding == 4

    # 따라가기: _MultiProcessingDataLoaderIter._next_data
    first = it._next_data()
    assert torch.equal(first[0], batches[0][0]) and first[1][0].item() in worker_pids
    # 따라가기: _MultiProcessingDataLoaderIter._send_idx
    assert it._send_idx == 5 and it._rcvd_idx == 1 and it._task_info == {1: (1,), 2: (0,), 3: (1,), 4: (0,)}

    # 따라가기: _MultiProcessingDataLoaderIter._try_get_data
    ok, (idx, data) = it._try_get_data(timeout=10)
    it._tasks_outstanding -= 1
    assert ok and idx == 2 and idx != it._rcvd_idx
    it._task_info[idx] += (data,)
    rest = list(it)
    assert [b[0].flatten().tolist() for b in rest] == [[2, 3], [4, 5], [6, 7], [8, 9]]
    assert {b[1][0].item() for b in [first] + rest} == worker_pids
    del it

    bad = PidDataset(fail_at=5)
    index_queue, data_queue, done_event = queue.Queue(), multiprocessing.Queue(), threading.Event()
    index_queue.put((0, [0, 1]))
    index_queue.put((1, [4, 5]))
    saved_signals = {s: signal.getsignal(s) for s in (signal.SIGBUS, signal.SIGSEGV, signal.SIGTERM, signal.SIGFPE)}
    saved_rngs = (torch.random.get_rng_state(), random.getstate(), np.random.get_state(), torch.get_num_threads())
    # 따라가기: worker_py._worker_loop
    # 네이티브: torch/csrc/DataLoader.cpp :: THPModule_setWorkerSignalHandlers
    worker_thread = threading.Thread(target=worker_py._worker_loop, args=(
        _DatasetKind.Map, [bad], index_queue, data_queue, done_event, True, default_collate,
        False, 123, None, 0, 2, False, None))
    worker_thread.start()
    in_process_batch = data_queue.get(timeout=10)
    wrapped = data_queue.get(timeout=10)
    done_event.set()
    index_queue.put(None)
    worker_thread.join(10)
    for s, handler in saved_signals.items():
        signal.signal(s, handler)
    torch.random.set_rng_state(saved_rngs[0]), random.setstate(saved_rngs[1]), np.random.set_state(saved_rngs[2])
    torch.set_num_threads(saved_rngs[3])
    assert not worker_thread.is_alive() and worker_py._worker_info is None
    assert in_process_batch[0] == 0 and torch.equal(in_process_batch[1][0], batches[0][0])
    assert in_process_batch[1][1].tolist() == [main_pid, main_pid] and in_process_batch[1][2].tolist() == [0, 0]
    assert wrapped[0] == 1 and isinstance(wrapped[1], ExceptionWrapper) and wrapped[1].exc_type is ValueError
    try:
        # 따라가기: ExceptionWrapper.reraise
        wrapped[1].reraise()
    except ValueError as e:
        assert str(e).startswith("Caught ValueError in DataLoader worker process 0") and "bad index 5" in str(e)

    bad_it = iter(DataLoader(bad, batch_size=2, num_workers=2))
    try:
        list(bad_it)
        raise AssertionError("worker error was not re-raised")
    except ValueError as e:
        assert "Caught ValueError in DataLoader worker process 0" in str(e) and "bad index 5" in str(e)
    # 따라가기: _MultiProcessingDataLoaderIter._shutdown_workers
    bad_it._shutdown_workers()
    assert all(not w.is_alive() for w in bad_it._workers)


if __name__ == "__main__":
    main()
