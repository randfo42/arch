import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import mlir
from jax._src.random import core as random_core
from jax._src.random import prng
from jax._src.random import threefry2x32

key = jax.random.key(0)
k1, k2 = jax.random.split(key)
a = jax.random.normal(k1, (3,))

# 따라가기: random_core.resolve_prng_impl
impl = random_core.resolve_prng_impl(None)
# 따라가기: threefry2x32.threefry_prng_impl
assert impl is threefry2x32.threefry_prng_impl
# 따라가기: prng.random_seed
key_seed = prng.random_seed(0, impl=impl)
# 따라가기: prng.random_seed_impl_base
seed_data = prng.random_seed_impl_base(jnp.asarray(np.int64(0)), impl=impl)
# 따라가기: threefry2x32.threefry_seed
assert np.array_equal(threefry2x32.threefry_seed(jnp.asarray(np.int64(0))), seed_data)

# 따라가기: prng.PRNGKeyArray
assert type(key) is prng.PRNGKeyArray and type(k1) is prng.PRNGKeyArray
# 따라가기: prng.PRNGKeyArray._impl
assert key._impl is impl and key._impl.split is threefry2x32.threefry_split
# 따라가기: prng.PRNGKeyArray._base_array
base = key._base_array
assert base.dtype == np.uint32 and base.shape == impl.key_shape == (2,)
# 따라가기: jax.random.key_data
assert np.array_equal(jax.random.key_data(key), base)
assert np.array_equal(jax.random.key_data(key_seed), seed_data) and np.array_equal(seed_data, base)

# 따라가기: random_core._check_prng_key
checked, was_wrapped = random_core._check_prng_key("split", key)
assert checked is key and was_wrapped is False
# 따라가기: random_core._split
keys_inner = random_core._split(key, 2)
# 따라가기: prng.random_split
keys_prng = prng.random_split(key, shape=(2,))
# 따라가기: prng.random_split_p
keys_bind = prng.random_split_p.bind(key, shape=(2,), out_sharding=None)
# 따라가기: prng.random_split_impl_base
split_data = prng.random_split_impl_base(impl, base, key.ndim, shape=(2,))
# 따라가기: threefry2x32.threefry_split
raw_split = threefry2x32.threefry_split(base, (2,))
# 따라가기: jax.config.jax_threefry_partitionable
assert jax.config.jax_threefry_partitionable is True
assert type(threefry2x32._threefry_split).__name__ == "PjitFunction"
# 따라가기: threefry2x32._threefry_split
# 네이티브: jaxlib/pjit.cc :: PjitFunction::Call
raw_jit = threefry2x32._threefry_split(base, (2,), None)
# 따라가기: threefry2x32._threefry_split_foldlike
raw_foldlike = threefry2x32._threefry_split_foldlike(base, (2,), None)
# 따라가기: prng.iota_2x32_shape
counts_hi, counts_lo = prng.iota_2x32_shape((2,))
assert counts_hi.tolist() == [0, 0] and counts_lo.tolist() == [0, 1]
# 따라가기: threefry2x32.threefry2x32_p
bits_hi, bits_lo = threefry2x32.threefry2x32_p.bind(base[0], base[1], counts_hi, counts_lo)
raw_hash = jnp.stack([bits_hi, bits_lo], axis=1)

user_split = jax.random.key_data(jax.random.split(key))
for keys_arr in (keys_inner, keys_prng, keys_bind):
    assert type(keys_arr) is prng.PRNGKeyArray and keys_arr.shape == (2,)
    assert np.array_equal(jax.random.key_data(keys_arr), user_split)
for raw in (split_data, raw_split, raw_jit, raw_foldlike, raw_hash):
    assert np.array_equal(raw, user_split)
assert np.array_equal(jax.random.key_data(k1), raw_hash[0])
assert np.array_equal(jax.random.key_data(k2), raw_hash[1])
assert not np.array_equal(jax.random.key_data(k1), jax.random.key_data(k2))

# 따라가기: random_core._normal
# 네이티브: jaxlib/pjit.cc :: PjitFunction::Call
normal_inner = random_core._normal(k1, (3,), jnp.float32, "low", None)
assert np.array_equal(normal_inner, a)
lo = np.nextafter(np.float32(-1.0), np.float32(0.0))
# 따라가기: random_core._uniform
u = random_core._uniform(k1, lo, np.float32(1.0), (3,), jnp.float32)
# 따라가기: random_core._random_bits
bits = random_core._random_bits(k1, 32, (3,))
# 따라가기: prng.random_bits
(bits_prng,) = prng.random_bits(k1, 32, (3,))
# 따라가기: lax.erf_inv
assert np.allclose(np.float32(np.sqrt(2)) * lax.erf_inv(u), a)

# 따라가기: mlir._lowerings
# 따라가기: prng.random_bits_lowering
assert mlir._lowerings[prng.random_bits_p].rule is prng.random_bits_lowering
# 따라가기: prng._call_impl_random_bits
(bits_impl,) = prng._call_impl_random_bits(impl, k1._base_array, 32, (3,), 1)
# 따라가기: threefry2x32.threefry_random_bits
bits_fry = threefry2x32.threefry_random_bits(k1._base_array, 32, (3,))
# 따라가기: prng._raw_bits_to_random_bits
(bits_xor,) = prng._raw_bits_to_random_bits(impl, k1._base_array, 32, (3,))
# 따라가기: threefry2x32._threefry_raw_bits_partitionable
raw_hi, raw_lo = threefry2x32._threefry_raw_bits_partitionable(k1._base_array, (3,))
c_hi, c_lo = prng.iota_2x32_shape((3,))
hash_hi, hash_lo = threefry2x32.threefry2x32_p.bind(k1._base_array[0], k1._base_array[1], c_hi, c_lo)
assert np.array_equal(raw_hi, hash_hi) and np.array_equal(raw_lo, hash_lo)
# 따라가기: lax.bitwise_xor
bits_hash = lax.bitwise_xor(hash_hi, hash_lo)
for b in (bits_prng, bits_impl, bits_fry, bits_xor, bits_hash):
    assert b.dtype == np.uint32 and np.array_equal(b, bits)

assert np.array_equal(jax.random.normal(k1, (3,)), a)
assert not np.array_equal(jax.random.normal(k2, (3,)), a)

try:
    jax.random.normal(jax.random.split(key), (3,))
    raise AssertionError
except ValueError as e:
    assert "accepts a single key" in str(e)
