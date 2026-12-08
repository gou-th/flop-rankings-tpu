# When FLOP-based Latency Rankings Reverse Across Accelerator Generations

Paper: https://arxiv.org/abs/2612.08656

Benchmark script for the paper, along with the exact commands used to
provision and run it on Google Cloud TPU v5p and v6e.

## Script: `benchmark_script.py`

Benchmarks a dense MLP block against a low-rank factorization of the same
input and output width, both mapping `K=768` to `N=4096`, for four
bottleneck widths `R ∈ {384, 512, 640, 768}` and eight token counts
`M ∈ {2048, 4096, 6144, 8192, 10240, 12288, 16384, 24576}`.

- **Dense:** `X (M×768) @ W (768×4096)`
- **Low-rank:** `X (M×768) @ W1 (768×R) @ W2 (R×4096)`, with the
  intermediate activation forced to materialize in HBM via
  `jax.lax.optimization_barrier` so the compiler cannot fuse the two
  matrix multiplications and eliminate the intermediate's byte traffic.

This script produces the rank sweep behind Figures 2–5 and Table 3 of the
paper. Tables 1 and 2 come from a separate run of the same benchmark at
`R=512`.

### Method

Each configuration is timed with `jax.jit(jax.vmap(fn))` over a batch of 8
independent problem instances, each with its own randomly initialized
weights, so that byte traffic scales linearly with batch size rather than
being amortized across it. Reported latency is the median of 20 timed
calls (after one discarded warm-up call for compilation), divided by the
batch size giving a per-instance latency in microseconds. No explicit
device sharding (`pmap`/`shard_map`) is used, so each measurement reflects
single-chip latency regardless of the number of chips attached to the TPU
VM.

### Environment

- JAX 0.6.2, jaxlib 0.6.2, libtpu 0.0.17
- Precision: bfloat16
- TPU runtime: `v2-alpha-tpuv5` (v5p), `v2-alpha-tpuv6e` (v6e)

### Usage

```bash
python3 benchmark_script.py
```

Output is printed to stdout as one block per `R` value, one line per `M`,
reporting dense latency, low-rank latency and their ratio
(low-rank / dense).

## Google Cloud TPU Provisioning and Execution

All measurements were run on Google Cloud Platform. All commands were run
from Google Cloud Shell. Both chip generations were provisioned as queued
resources on a spot allocation.

### TPU v5p

```bash
# Provision
gcloud alpha compute tpus queued-resources create v5p-req \
  --node-id=my-v5p \
  --zone=us-east5-a \
  --accelerator-type=v5p-8 \
  --runtime-version=v2-alpha-tpuv5 \
  --provisioning-model=SPOT \
  --internal-ips

# Poll until state: ACTIVE
gcloud compute tpus queued-resources describe v5p-req --zone=us-east5-a

# Connect
gcloud alpha compute tpus tpu-vm ssh my-v5p \
  --zone=us-east5-a --tunnel-through-iap

# On the TPU VM: install JAX with TPU support
pip install "jax[tpu]" \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# From a separate Cloud Shell session: transfer the script
gcloud alpha compute tpus tpu-vm scp benchmark_script.py \
  my-v5p:~/benchmark_script.py \
  --zone=us-east5-a --tunnel-through-iap

# On the TPU VM: run
python3 benchmark_script.py

# Teardown
gcloud compute tpus tpu-vm delete my-v5p \
  --zone=us-east5-a --quiet
gcloud compute tpus queued-resources delete v5p-req \
  --zone=us-east5-a --quiet
```

### TPU v6e

```bash
# Provision
gcloud alpha compute tpus queued-resources create v6e-req \
  --node-id=my-v6e \
  --zone=asia-northeast1-b \
  --accelerator-type=v6e-4 \
  --runtime-version=v2-alpha-tpuv6e \
  --provisioning-model=SPOT \
  --internal-ips

# Poll until state: ACTIVE
gcloud compute tpus queued-resources describe v6e-req \
  --zone=asia-northeast1-b

# Connect
gcloud alpha compute tpus tpu-vm ssh my-v6e \
  --zone=asia-northeast1-b --tunnel-through-iap

# On the TPU VM: install JAX with TPU support
pip install "jax[tpu]" \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# From a separate Cloud Shell session: transfer the script
gcloud alpha compute tpus tpu-vm scp benchmark_script.py \
  my-v6e:~/benchmark_script.py \
  --zone=asia-northeast1-b --tunnel-through-iap

# On the TPU VM: run
python3 benchmark_script.py

# Teardown
gcloud compute tpus tpu-vm delete my-v6e \
  --zone=asia-northeast1-b --quiet
gcloud compute tpus queued-resources delete v6e-req \
  --zone=asia-northeast1-b --quiet
```

### Notes

- `v5p-8` and `v6e-4` were selected to match physical chip count (4
  chips) across generations, since `v5p`'s smallest available slice is
  8 cores at a 2×2×1 topology (4 chips) and `v6e`'s smallest matching
  slice is 4 cores (4 chips).
