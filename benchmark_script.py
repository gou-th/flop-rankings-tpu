"""
Benchmarks dense vs. low-rank MLP block latency on TPU, both ending at the same output width N=4096, across four widths R.

Dense: X (M x 768) @ W (768 x 4096)
Low-rank: X (M x 768) @ W1 (768 x R) @ W2 (R x 4096)
"""

import jax
import jax.numpy as jnp
import time
from jax import random

K = 768
N = 4096
DTYPE = jnp.bfloat16
BATCH = 8
ITERS = 20

M_VALUES = (2048, 4096, 6144, 8192, 10240, 12288, 16384, 24576)
R_VALUES = (384, 512, 640, 768)


def dense(x, w):
    return x @ w


def lowrank(x, w1, w2):
    h = x @ w1
    h = jax.lax.optimization_barrier(h)
    return h @ w2


def benchmark(fn, args, batch=BATCH, iters=ITERS):
    vfn = jax.jit(jax.vmap(fn, in_axes=(0,) * len(args)))
    vfn(*args).block_until_ready()

    times = []
    for _ in range(iters):
        start = time.perf_counter()
        out = vfn(*args)
        out.block_until_ready()
        times.append((time.perf_counter() - start) / batch)

    times.sort()
    return times[len(times) // 2] * 1e6


def main():
    key = random.PRNGKey(0)
    print(f"N={N}")

    for r in R_VALUES:
        print(f"R={r}")
        for m in M_VALUES:
            k1, k2, k3, k4 = random.split(random.fold_in(key, m * 10 + r), 4)
            x = random.normal(k1, (BATCH, m, K), dtype=DTYPE)
            w_dense = random.normal(k2, (BATCH, K, N), dtype=DTYPE)
            w1 = random.normal(k3, (BATCH, K, r), dtype=DTYPE)
            w2 = random.normal(k4, (BATCH, r, N), dtype=DTYPE)

            t_dense = benchmark(dense, (x, w_dense))
            t_lowrank = benchmark(lowrank, (x, w1, w2))
            print(f"  M={m:6d}  dense={t_dense:7.1f}us  "
                  f"lowrank={t_lowrank:7.1f}us  "
                  f"ratio={t_lowrank / t_dense:.2f}")

    print(f"\nchip count: {jax.device_count()}")


if __name__ == "__main__":
    main()