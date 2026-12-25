import inspect

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler
from torch.utils.data import dataloader as dataloader_py
from torch.utils.data._utils import fetch as fetch_py
from torch.utils.data._utils.collate import default_collate

getitem_calls = []


class PairDataset(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, i):
        getitem_calls.append(i)
        return torch.tensor([i, i]), i


ds = PairDataset()
loader = DataLoader(ds, batch_size=2)
batches = list(loader)
for xb, yb in batches:
    assert xb.shape[1] == 2 and torch.equal(xb[:, 0], yb)
assert getitem_calls == [0, 1, 2, 3, 4]

# 따라가기: loader.sampler
assert type(loader.sampler) is SequentialSampler and loader.sampler.data_source is ds
# 따라가기: loader.batch_sampler
assert type(loader.batch_sampler) is BatchSampler and loader.batch_sampler.sampler is loader.sampler
assert loader.batch_sampler.batch_size == 2 and loader.batch_sampler.drop_last is False
# 따라가기: loader.collate_fn
assert loader.collate_fn is default_collate
# 따라가기: dataloader_py._DatasetKind
assert loader._dataset_kind == dataloader_py._DatasetKind.Map
# 따라가기: DataLoader._auto_collation
assert loader._auto_collation is True
# 따라가기: DataLoader._index_sampler
assert loader._index_sampler is loader.batch_sampler

getitem_calls.clear()
# 따라가기: DataLoader.__iter__
it = DataLoader.__iter__(loader)
# 따라가기: DataLoader._get_iterator
# 따라가기: dataloader_py._SingleProcessDataLoaderIter
assert type(it) is type(loader._get_iterator()) is dataloader_py._SingleProcessDataLoaderIter
# 따라가기: dataloader_py._SingleProcessDataLoaderIter.__init__
dataloader_py._SingleProcessDataLoaderIter.__init__(it, loader)
assert it._index_sampler is loader.batch_sampler
# 따라가기: it._sampler_iter
assert inspect.isgenerator(it._sampler_iter)
assert inspect.getgeneratorstate(it._sampler_iter) == inspect.GEN_CREATED
# 따라가기: dataloader_py._DatasetKind.create_fetcher
fetcher = dataloader_py._DatasetKind.create_fetcher(loader._dataset_kind, ds, True, default_collate, False)
# 따라가기: fetch_py._MapDatasetFetcher
assert type(it._dataset_fetcher) is type(fetcher) is fetch_py._MapDatasetFetcher
assert it._dataset_fetcher.dataset is ds and it._dataset_fetcher.collate_fn is default_collate
assert getitem_calls == []

# 따라가기: dataloader_py._BaseDataLoaderIter.__next__
first = dataloader_py._BaseDataLoaderIter.__next__(it)
assert getitem_calls == [0, 1]
assert torch.equal(first[0], batches[0][0]) and torch.equal(first[1], batches[0][1])
# 따라가기: dataloader_py._SingleProcessDataLoaderIter._next_data
second = it._next_data()
assert torch.equal(second[0], batches[1][0]) and getitem_calls == [0, 1, 2, 3]

getitem_calls.clear()
# 따라가기: dataloader_py._BaseDataLoaderIter._next_index
idx = it._next_index()
assert idx == [4] and getitem_calls == []
assert not hasattr(ds, "__getitems__")
# 따라가기: fetch_py._MapDatasetFetcher.fetch
fetched = it._dataset_fetcher.fetch(idx)
assert getitem_calls == [4]
samples = [ds[i] for i in idx]
# 따라가기: loader.collate_fn
manual = loader.collate_fn(samples)
# 네이티브: aten/src/ATen/native/TensorShape.cpp :: Tensor stack(TensorList tensors, int64_t dim)
xb_by_hand = torch.stack([x for x, _ in samples], 0)
# 네이티브: torch/csrc/utils/tensor_new.cpp :: tensor_ctor
yb_by_hand = torch.tensor([y for _, y in samples])
for batch in (fetched, manual, [xb_by_hand, yb_by_hand]):
    assert torch.equal(batch[0], batches[2][0]) and torch.equal(batch[1], batches[2][1])
assert fetched[0].shape == (1, 2) and torch.equal(fetched[1], torch.tensor([4]))
try:
    next(it)
    raise AssertionError
except StopIteration:
    assert inspect.getgeneratorstate(it._sampler_iter) == inspect.GEN_CLOSED

assert list(loader.batch_sampler) == [[0, 1], [2, 3], [4]]
assert len(loader) == len(loader.batch_sampler) == 3 and batches[-1][0].shape[0] == 1
dropping = DataLoader(ds, batch_size=2, drop_last=True)
assert list(dropping.batch_sampler) == [[0, 1], [2, 3]] and len(dropping) == 2 == len(list(dropping))
