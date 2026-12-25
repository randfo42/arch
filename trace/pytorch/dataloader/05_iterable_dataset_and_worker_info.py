import itertools
import math

import torch
from torch.utils.data import BatchSampler, DataLoader, IterableDataset
from torch.utils.data import dataloader as dataloader_py
from torch.utils.data._utils import fetch as fetch_py
from torch.utils.data._utils import worker as worker_py
from torch.utils.data._utils.collate import default_collate


class Stream(IterableDataset):
    def __init__(self, start, end):
        self.start, self.end = start, end

    def __iter__(self):
        return iter(range(self.start, self.end))


class ShardedStream(Stream):
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker_id, num_workers = (0, 1) if info is None else (info.id, info.num_workers)
        per_worker = math.ceil((self.end - self.start) / num_workers)
        lo = self.start + worker_id * per_worker
        hi = min(lo + per_worker, self.end)
        for value in range(lo, hi):
            yield value, worker_id, num_workers, info is not None and info.dataset is self


def main():
    ds = Stream(0, 6)
    loader = DataLoader(ds, batch_size=4)
    batches = list(loader)
    assert [b.tolist() for b in batches] == [[0, 1, 2, 3], [4, 5]]

    # 따라가기: dataloader_py._DatasetKind
    assert loader._dataset_kind == dataloader_py._DatasetKind.Iterable
    # 따라가기: dataloader_py._InfiniteConstantSampler
    assert type(loader.sampler) is dataloader_py._InfiniteConstantSampler
    assert list(itertools.islice(loader.sampler, 3)) == [None, None, None]
    assert type(loader.batch_sampler) is BatchSampler and loader.batch_sampler.sampler is loader.sampler
    for bad_kwargs in ({"shuffle": True}, {"sampler": [0, 1]}):
        try:
            DataLoader(ds, **bad_kwargs)
            raise AssertionError
        except ValueError as e:
            assert "expected unspecified" in str(e)

    # 따라가기: DataLoader._get_iterator
    it = loader._get_iterator()
    # 따라가기: dataloader_py._SingleProcessDataLoaderIter
    assert type(it) is dataloader_py._SingleProcessDataLoaderIter
    # 따라가기: dataloader_py._DatasetKind.create_fetcher
    fetcher = dataloader_py._DatasetKind.create_fetcher(loader._dataset_kind, ds, True, default_collate, False)
    # 따라가기: fetch_py._IterableDatasetFetcher
    assert type(it._dataset_fetcher) is type(fetcher) is fetch_py._IterableDatasetFetcher
    # 따라가기: fetch_py._IterableDatasetFetcher.dataset_iter
    assert type(fetcher.dataset_iter) is type(iter(range(0))) and fetcher.ended is False
    try:
        # 따라가기: DataLoader.__len__
        DataLoader.__len__(loader)
        raise AssertionError
    except TypeError as e:
        assert "has no len()" in str(e)
    # 따라가기: dataloader_py._SingleProcessDataLoaderIter._next_data
    assert torch.equal(it._next_data(), batches[0]) and torch.equal(next(it), batches[1])
    # 따라가기: dataloader_py._BaseDataLoaderIter._next_index
    possibly_batched_index = it._next_index()
    assert possibly_batched_index == [None, None, None, None]
    # 따라가기: fetch_py._IterableDatasetFetcher.fetch
    assert torch.equal(fetcher.fetch(possibly_batched_index), batches[0])
    assert torch.equal(fetcher.fetch([None] * 4), batches[1]) and fetcher.ended is True
    try:
        fetcher.fetch([None] * 4)
        raise AssertionError
    except StopIteration:
        assert fetcher.ended is True
    dropping = fetch_py._IterableDatasetFetcher(ds, True, default_collate, True)
    assert torch.equal(dropping.fetch([None] * 4), batches[0])
    try:
        dropping.fetch([None] * 4)
        raise AssertionError
    except StopIteration:
        assert [b.tolist() for b in DataLoader(ds, batch_size=4, drop_last=True)] == [[0, 1, 2, 3]]

    duplicated = [v for b in DataLoader(ds, batch_size=4, num_workers=2) for v in b.tolist()]
    assert sorted(duplicated) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]

    assert worker_py._worker_info is None and torch.utils.data.get_worker_info() is None
    sharded = ShardedStream(0, 6)
    rows = list(DataLoader(sharded, batch_size=None, num_workers=2))
    assert sorted(int(r[0]) for r in rows) == [0, 1, 2, 3, 4, 5]
    assert {(int(r[0]), int(r[1])) for r in rows} == {(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1)}
    assert all(int(r[2]) == 2 and bool(r[3]) for r in rows)
    assert [r[1:] for r in sharded] == [(0, 1, False)] * 6

    # 따라가기: worker_py.WorkerInfo
    fake_info = worker_py.WorkerInfo(id=0, num_workers=2, seed=0, dataset=sharded)
    try:
        # 따라가기: worker_py._worker_info
        worker_py._worker_info = fake_info
        # 따라가기: ShardedStream.__iter__
        worker0_share = list(ShardedStream.__iter__(sharded))
        # 따라가기: torch.utils.data.get_worker_info
        assert torch.utils.data.get_worker_info() is fake_info
    finally:
        worker_py._worker_info = None
    assert worker0_share == [(0, 0, 2, True), (1, 0, 2, True), (2, 0, 2, True)]
    assert torch.utils.data.get_worker_info() is None


if __name__ == "__main__":
    main()
