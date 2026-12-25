import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils import collate as collate_mod
from torch.utils.data._utils.collate import (
    collate,
    collate_int_fn,
    collate_str_fn,
    collate_tensor_fn,
    default_collate,
    default_collate_fn_map,
    default_convert,
)
from torch.utils.data._utils.fetch import _MapDatasetFetcher


class DictDataset(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return {"x": torch.tensor([float(i), i + 0.5]), "y": i, "name": f"s{i}"}


class VarLenDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, i):
        return torch.arange(i + 2, dtype=torch.float32)


def pad_collate(samples):
    return pad_sequence(samples, batch_first=True)


ds = DictDataset()
loader = DataLoader(ds, batch_size=2)
it = iter(loader)
batch = next(it)

assert torch.utils.data.default_collate is default_collate
assert loader.collate_fn is default_collate
# 따라가기: _MapDatasetFetcher
assert isinstance(it._dataset_fetcher, _MapDatasetFetcher)
# 따라가기: _BaseDatasetFetcher.collate_fn
assert it._dataset_fetcher.collate_fn is default_collate

samples = [ds[0], ds[1]]
# 따라가기: collate_mod.default_collate
batch_default = collate_mod.default_collate(samples)
# 따라가기: collate_mod.collate
batch_generic = collate(samples, collate_fn_map=default_collate_fn_map)

registered_types = list(default_collate_fn_map)
assert registered_types[0] is torch.Tensor
assert {float, int, str, bytes} <= set(registered_types)
assert dict not in default_collate_fn_map

# 따라가기: collate_mod.collate_tensor_fn
# 네이티브: aten/src/ATen/native/native_functions.yaml :: - func: stack(Tensor[] tensors, int dim=0) -> Tensor
x_batch = collate_tensor_fn([s["x"] for s in samples], collate_fn_map=default_collate_fn_map)
# 따라가기: collate_mod.collate_int_fn
# 네이티브: torch/csrc/autograd/python_torch_functions_manual.cpp :: THPVariable_tensor
# 네이티브: torch/csrc/utils/tensor_new.cpp :: tensor_ctor
y_batch = collate_int_fn([s["y"] for s in samples], collate_fn_map=default_collate_fn_map)
# 따라가기: collate_mod.collate_str_fn
name_batch = collate_str_fn([s["name"] for s in samples], collate_fn_map=default_collate_fn_map)

assert batch.keys() == batch_default.keys() == batch_generic.keys() == {"x", "y", "name"}
assert torch.equal(batch["x"], torch.stack([ds[0]["x"], ds[1]["x"]], 0))
assert torch.equal(batch["x"], x_batch) and batch["x"].shape == (2, 2)
assert torch.equal(batch["y"], y_batch) and y_batch.dtype == torch.int64
assert batch["name"] == name_batch == ["s0", "s1"]
assert collate_mod.collate_float_fn([0.5, 1.5]).dtype == torch.float64

tuple_samples = [(ds[0]["x"], 0), (ds[1]["x"], 1)]
tuple_batch = default_collate(tuple_samples)
xs, ys = zip(*tuple_samples)
assert isinstance(tuple_batch, list) and len(tuple_batch) == 2
assert torch.equal(tuple_batch[0], collate_tensor_fn(list(xs)))
assert torch.equal(tuple_batch[1], collate_int_fn(list(ys)))

var_ds = VarLenDataset()
try:
    next(iter(DataLoader(var_ds, batch_size=2)))
    raise AssertionError
except RuntimeError as e:
    assert "stack expects each tensor to be equal size" in str(e)

pad_loader = DataLoader(var_ds, batch_size=2, collate_fn=pad_collate)
assert pad_loader.collate_fn is pad_collate
padded = next(iter(pad_loader))
# 따라가기: pad_sequence
# 네이티브: aten/src/ATen/native/PackedSequence.cpp :: Tensor pad_sequence(
padded_direct = pad_sequence([var_ds[0], var_ds[1]], batch_first=True)
assert padded.shape == (2, 3) and torch.equal(padded, padded_direct)
assert padded[0, 2].item() == 0.0

my_map = dict(default_collate_fn_map)
my_map[str] = lambda names, *, collate_fn_map: [n.upper() for n in names]
custom_batch = collate(samples, collate_fn_map=my_map)
assert custom_batch["name"] == ["S0", "S1"]
assert default_collate_fn_map[str] is collate_str_fn

single_loader = DataLoader(ds, batch_size=None)
# 따라가기: default_convert
assert single_loader.collate_fn is default_convert
single = next(iter(single_loader))
assert single["x"].shape == (2,) and single["y"] == 0
