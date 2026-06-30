# SOLBench-H800

A unified benchmark harness for GPU operator workspaces on **H800 / sm_90**.

The design is **one engine, many thin per-op adapters**. `harness.py` is
operator-agnostic — it only knows how to:

1. **Time** a kernel with launch overhead removed,
2. Convert `(flops, bytes, latency)` into **MFU%** / **BW-util%** against the
   *hardware ceilings*, and
3. **Aggregate** per-workload values into a geomean latency plus peak utilisation.

> No torch-eager baseline / speedup is computed here — this measures kernels
> against the silicon, not against another implementation.

Each operator plugs in by dropping a `bench_spec.py` into its own workspace
directory. The engine imports that module in isolation, runs every workload,
and prints a per-workload table plus a per-op summary.

---

## Hardware ceilings (H800)

| Ceiling | Value |
|---|---|
| `HBM_PEAK` | 3.35 TB/s |
| `TC_PEAK` bf16 / fp16 | 989 TFLOP/s |
| `TC_PEAK` fp8 | 1979 TFLOP/s |

Per-workload metrics:

```
latency_us  = single-call latency with launch overhead amortised
bw_util_pct = bytes_moved(wl) / latency / HBM_PEAK
mfu_pct     = flops(wl)       / latency / TC_PEAK(dtype)
```

Per-op aggregation: `geomean(latency)` over all workloads; `peak(bw_util)` and
`peak(mfu)` over workloads; PASS count.

---

## Requirements

- An H800 (or other sm_90) GPU — the harness asserts `torch.cuda.is_available()`.
- PyTorch with CUDA.
- Whatever each op's `bench_spec.py` imports (e.g. Triton, FlashInfer, DeepGEMM).

---

## Layout

`harness.py` lives at the root and discovers each op via `REGISTRY`, which maps
an `op_id` to a workspace directory name:

```
<ROOT>/
├── harness.py
├── op-FlashInfer-023/
│   ├── bench_spec.py        # the adapter the harness imports
│   └── bench/               # added to sys.path; put helpers (ceiling/reference/…) here
└── op-L1-003/
    └── bench_spec.py
```

Registered ops: `002 003 005 013 017 018 019 020 023 024 L1-003 L1-011 L1-015`.

When importing a spec, the harness `chdir`s into the workspace, prepends both
the workspace and its `bench/` subdir to `sys.path`, and **purges every module
the import introduced** afterwards. This is what lets `--all` run many ops in
one process without one op's `ceiling` / `reference` / kernel module leaking
into the next.

---

## Usage

```bash
# one op: print every workload row + the summary line
python harness.py --op 023

# every registered op: one summary row each + a final table
python harness.py --all

# 3 representative workloads only (small / mid / large)
python harness.py --op 005 --smoke
python harness.py --all  --smoke

# write per-workload rows to a CSV
python harness.py --all --out results.csv
```

`--op <id>` and `--all` are mutually exclusive; one is required.

### Timing knobs

| Flag | Default | Meaning |
|---|---|---|
| `--n-batch` | 30 | back-to-back kernel launches per timed group (launch amortise) |
| `--warmup` | 25 | untimed warmup calls (absorbs JIT / autotune / cuBLAS-algo cold cost) |
| `--groups` | 5 | timed groups; the **median** group is reported |
| `--out` | — | path to write per-workload CSV |

**How the timing removes launch overhead:** after `--warmup` untimed calls, the
engine runs `--groups` groups. Each group enqueues `--n-batch` kernel launches
*back-to-back* between two `cuda.Event`s with **no sync in between**, so host
dispatch overlaps GPU execution. `elapsed / n_batch` is therefore the
launch-amortised kernel latency; the median across groups is taken.

---

## Output

**Per-workload row** (printed for `--op`, and the content of `--out` CSV):

```
op  workload_id  axes  latency_us  bw_util_pct  mfu_pct  cosine  passed
```

**Per-op summary** (the `--all` table):

```
op  name  dtype  geomean_us  peak_bw_pct  peak_mfu_pct  n_pass  n_total
```

---

## The `bench_spec.py` protocol

Each op's `<workspace>/bench_spec.py` must expose these module-level constants
and functions:

**Metadata**

| Symbol | Type | Meaning |
|---|---|---|
| `OP_ID` | `str` | short id, e.g. `"023"` |
| `NAME` | `str` | human label, e.g. `"rmsnorm h=1536"` |
| `DTYPE` | `str` | `"bf16"` / `"fp16"` / `"fp8"` — selects the MFU tensor-core ceiling |
| `KEPT` | `str` | label of the kept implementation (display only) |

**Workloads & data**

| Function | Returns | Meaning |
|---|---|---|
| `workloads()` | `list[wl]` | ascending by load; `wl` is any dict |
| `make_inputs(wl)` | inputs | tuple/dict, seeded & reproducible |
| `workload_id(wl)` | `str` | row id |
| `axes_summary(wl)` | `str` | short sweep-axis label for the row |

**Invocation**

| Function | Returns | Meaning |
|---|---|---|
| `candidate()` | callable | the kept impl, loaded once |
| `call(fn, inputs)` | output | invoke `fn` on `inputs` (hides arg shape from the engine) |
| `reference(inputs)` | oracle | correctness oracle, or `None` to skip the check |
| `check(out, ref, wl)` | `(passed: bool, cosine: float)` | correctness verdict |

**Cost model**

| Function | Returns | Meaning |
|---|---|---|
| `flops(wl)` | `int` | `0` for pure memory-bound ops |
| `bytes_moved(wl)` | `int` | `0` if not meaningful |

### Example: a memory-bound RMSNorm spec

```python
# op-FlashInfer-023/bench_spec.py
import torch

OP_ID = "023"
NAME  = "rmsnorm h=1536"
DTYPE = "bf16"
KEPT  = "triton-fused"

H   = 1536
EPS = 1e-6

def workloads():
    # ascending by number of rows (tokens); any dict shape you like
    return [{"rows": r} for r in (512, 2048, 8192, 32768)]

def workload_id(wl):  return f"rows{wl['rows']}"
def axes_summary(wl): return f"rows={wl['rows']} h={H}"

def make_inputs(wl):
    torch.manual_seed(0)                      # seeded & reproducible
    x = torch.randn(wl["rows"], H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(H,           device="cuda", dtype=torch.bfloat16)
    return x, w

def candidate():
    # import the kept kernel once; return the callable
    from kernels import rmsnorm_fused          # lives in op-FlashInfer-023/bench/
    return rmsnorm_fused

def call(fn, inputs):
    x, w = inputs
    return fn(x, w, EPS)

def reference(inputs):
    x, w = inputs
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf * rms).to(x.dtype) * w

def check(out, ref, wl):
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    return cos > 0.99, cos

def flops(wl):
    return 0                                   # memory-bound: report 0 FLOPs

def bytes_moved(wl):
    # read x, read w (broadcast, count once), write y; bf16 = 2 bytes
    rows = wl["rows"]
    return (rows * H + H + rows * H) * 2
```

Running it:

```bash
python harness.py --op 023
# op-023  rmsnorm h=1536  dtype=bf16  kept=triton-fused
#         workload                   axes      lat_us  bw_util%     mfu%    cosine  pass
#          rows512          rows=512 h=1536        ...     ...%      ...%   0.99998  PASS
#         ...
# ──────────────────────────────────────────────────────────────────────────────
# geomean延迟 = ...us   峰值BW = ...%   峰值MFU = ...%   PASS 4/4
```

For a **compute-bound** op (e.g. a GEMM or attention kernel), return a real
`flops(wl)` and the harness fills in a meaningful `mfu_pct`; set
`bytes_moved(wl)` to `0` (or vice-versa) when one side of the roofline isn't the
point.
