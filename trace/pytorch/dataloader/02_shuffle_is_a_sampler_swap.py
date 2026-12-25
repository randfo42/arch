import itertools

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, Sampler, SequentialSampler, TensorDataset

ds = TensorDataset(torch.arange(10))
g = torch.Generator().manual_seed(0)
loader = DataLoader(ds, batch_size=4, shuffle=True, generator=g)
order = [b[0].tolist() for b in loader]

# 따라가기: RandomSampler
assert type(loader.sampler) is RandomSampler
assert loader.sampler.generator is g
# 따라가기: BatchSampler
assert type(loader.batch_sampler) is BatchSampler
assert loader.batch_sampler.sampler is loader.sampler
assert (loader.batch_sampler.batch_size, loader.batch_sampler.drop_last) == (4, False)
assert type(DataLoader(ds, batch_size=4).sampler) is SequentialSampler

g2 = torch.Generator().manual_seed(0)
loader_again = DataLoader.__new__(DataLoader)
# 따라가기: DataLoader.__init__
DataLoader.__init__(loader_again, ds, batch_size=4, shuffle=True, generator=g2)
# 따라가기: DataLoader.__iter__
it = DataLoader.__iter__(loader_again)
# 따라가기: DataLoader._index_sampler
assert loader_again._index_sampler is loader_again.batch_sampler
g3 = torch.Generator().manual_seed(0)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: random_(Tensor(a!) self, *, Generator? generator=None)
# 네이티브: aten/src/ATen/native/Distributions.cpp :: Tensor& random_(Tensor& self, std::optional<Generator> gen)
base_seed = torch.empty((), dtype=torch.int64).random_(generator=g3).item()
# 따라가기: _BaseDataLoaderIter._base_seed
assert it._base_seed == base_seed
# 따라가기: _BaseDataLoaderIter._next_index
assert it._next_index() == order[0]

batch_sampler = BatchSampler(RandomSampler(ds, generator=g3), 4, False)
# 따라가기: BatchSampler.__iter__
batches = list(BatchSampler.__iter__(batch_sampler))
assert batches == order

g4 = torch.Generator().manual_seed(0)
torch.empty((), dtype=torch.int64).random_(generator=g4)
# 따라가기: RandomSampler.__iter__
sampler_order = list(RandomSampler.__iter__(RandomSampler(ds, generator=g4)))
assert sampler_order == list(itertools.chain.from_iterable(order))
g5 = torch.Generator().manual_seed(0)
torch.empty((), dtype=torch.int64).random_(generator=g5)
# 네이티브: aten/src/ATen/native/native_functions.yaml :: func: randperm.generator(SymInt n, *, Generator? generator
# 네이티브: aten/src/ATen/native/TensorFactories.cpp :: randperm_out_cpu
# 네이티브: aten/src/ATen/native/TensorFactories.cpp :: randperm_cpu
perm = torch.randperm(10, generator=g5).tolist()
assert perm == sampler_order
fresh = torch.Generator().manual_seed(0)
assert list(RandomSampler(ds, generator=fresh)) != perm


class EvenIndexSampler(Sampler[int]):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return iter(range(0, self.n, 2))

    def __len__(self):
        return (self.n + 1) // 2


my_sampler = EvenIndexSampler(len(ds))
even_loader = DataLoader(ds, batch_size=4, sampler=my_sampler)
assert even_loader.sampler is my_sampler
assert even_loader.batch_sampler.sampler is my_sampler
assert [b[0].tolist() for b in even_loader] == [[0, 2, 4, 6], [8]]

plain_list = [3, 1, 2]
list_loader = DataLoader(ds, batch_size=2, sampler=plain_list)
assert list_loader.sampler is plain_list
assert [b[0].tolist() for b in list_loader] == [[3, 1], [2]]

bucket_batches = [[0], [1, 2, 3], [4, 5], [6, 7, 8, 9]]
bucket_loader = DataLoader(ds, batch_sampler=bucket_batches)
assert bucket_loader.batch_size is None
assert bucket_loader.batch_sampler is bucket_batches
assert bucket_loader._index_sampler is bucket_batches
assert [len(b[0]) for b in bucket_loader] == [1, 3, 2, 4]

try:
    DataLoader(ds, shuffle=True, sampler=my_sampler)
    raise AssertionError
except ValueError as e:
    assert "mutually exclusive with shuffle" in str(e)

try:
    DataLoader(ds, batch_size=4, batch_sampler=bucket_batches)
    raise AssertionError
except ValueError as e:
    assert "batch_sampler option is mutually exclusive" in str(e)

torch.manual_seed(0)
global_order_1 = [b[0].tolist() for b in DataLoader(ds, batch_size=4, shuffle=True)]
torch.manual_seed(0)
global_order_2 = [b[0].tolist() for b in DataLoader(ds, batch_size=4, shuffle=True)]
assert global_order_1 == global_order_2
assert DataLoader(ds, shuffle=True).sampler.generator is None
