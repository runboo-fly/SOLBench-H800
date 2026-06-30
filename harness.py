#!/usr/bin/env python3
"""
Unified benchmark harness for all operator workspaces (H800 / sm_90).

ONE engine, many thin per-op adapters. The engine is operator-agnostic:
it only knows how to (1) time a kernel with launch overhead removed,
(2) turn (flops, bytes, latency) into MFU% / BW-util% against the HARDWARE
ceilings, and (3) aggregate per-workload values into a geomean latency plus
peak utilisation. NO torch-eager baseline / speedup is computed here.

Each op plugs in via a `bench_spec.py` placed in its workspace root, exposing
the protocol documented in `SPEC PROTOCOL` below. The engine imports that
module (with the op root on sys.path and cwd switched into it, then cleaned up
so `--all` cannot leak one op's `ceiling`/`reference` modules into another).

Hardware ceilings (H800):
  HBM_PEAK       = 3.35 TB/s
  TC_PEAK bf16   = 989  TFLOP/s   (== fp16)
  TC_PEAK fp8    = 1979 TFLOP/s

Metrics per workload:
  latency_us  : single-call latency with launch overhead amortised
  bw_util_pct : bytes_moved(wl) / latency / HBM_PEAK
  mfu_pct     : flops(wl)       / latency / TC_PEAK(dtype)

Aggregation per op:
  geomean(latency) over all workloads;  peak(bw_util), peak(mfu) over workloads;
  PASS count.

Timing (removes launch overhead, per design decision):
  warmup `--warmup` calls (untimed, absorbs JIT/autotune/cuBLAS-algo cold cost),
  then `--groups` groups; each group enqueues `--n-batch` kernel launches BACK TO
  BACK between two cuda.Events with NO sync in between -> host dispatch overlaps
  GPU execution, so elapsed/n_batch is the launch-amortised kernel latency.
  Median across groups.

CLI:
  python harness.py --op 023            # one op: every workload row + summary
  python harness.py --all               # every op: one summary row each + table
  python harness.py --op 005 --smoke    # 3 representative workloads (small/mid/large)
  python harness.py --all  --smoke      # smoke across all ops
  options: --n-batch 30  --warmup 25  --groups 5  --out results.csv

SPEC PROTOCOL  (each op's <workspace>/bench_spec.py must expose):
  OP_ID            : str   short id, e.g. "023"
  NAME             : str   human label, e.g. "rmsnorm h=1536"
  DTYPE            : str   "bf16" | "fp16" | "fp8"  (selects MFU TC ceiling)
  KEPT             : str   label of the kept implementation (display only)
  def workloads()              -> list[wl]   # ASCENDING by load; wl is any dict
  def make_inputs(wl)          -> inputs     # tuple/dict, seeded & reproducible
  def candidate()              -> callable   # the kept impl (loaded once)
  def call(fn, inputs)         -> output     # invoke kept on inputs (hides arg shape)
  def reference(inputs)        -> oracle     # correctness oracle (or None to skip)
  def check(out, ref, wl)      -> (passed: bool, cosine: float)
  def flops(wl)                -> int        # 0 for pure memory-bound ops
  def bytes_moved(wl)          -> int        # 0 if not meaningful
  def workload_id(wl)          -> str
  def axes_summary(wl)         -> str        # short sweep-axis label for the row
"""
import argparse
import csv
import importlib.util
import math
import os
import statistics
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))

HBM_PEAK = 3.35e12
TC_PEAK = {"bf16": 989e12, "fp16": 989e12, "fp8": 1979e12}

# op id -> workspace dir name (relative to ROOT). bench_spec.py lives in each dir.
REGISTRY = {
    "002": "op-FlashInfer-002",
    "003": "op-FlashInfer-003",
    "005": "op-FlashInfer-005",
    "013": "op-FlashInfer-013",
    "017": "op-FlashInfer-017",
    "018": "op-FlashInfer-018",
    "019": "op-FlashInfer-019",
    "020": "op-FlashInfer-020",
    "023": "op-FlashInfer-023",
    "024": "op-FlashInfer-024",
    "L1-003": "op-L1-003",
    "L1-011": "op-L1-011",
    "L1-015": "op-L1-015",
}


# --------------------------------------------------------------------------- #
# Spec loading (isolated so --all cannot cross-contaminate modules)
# --------------------------------------------------------------------------- #
def load_spec(op_id):
    """Import <workspace>/bench_spec.py with the op root on sys.path and cwd
    switched into it. Returns (spec_module, cleanup_fn). cleanup_fn restores
    cwd/sys.path and purges every module the import introduced, so the next op
    gets a fresh `ceiling` / `reference` / kernel module."""
    ws = os.path.join(ROOT, REGISTRY[op_id])
    spec_path = os.path.join(ws, "bench_spec.py")
    if not os.path.exists(spec_path):
        raise FileNotFoundError(f"no bench_spec.py for op {op_id}: {spec_path}")

    prev_cwd = os.getcwd()
    prev_path = list(sys.path)
    prev_mods = set(sys.modules)

    os.chdir(ws)
    sys.path.insert(0, os.path.join(ws, "bench"))
    sys.path.insert(0, ws)

    mod_name = f"bench_spec_{op_id.replace('-', '_')}"

    def cleanup():
        os.chdir(prev_cwd)
        sys.path[:] = prev_path
        # Purge ONLY modules whose source lives under this op's workspace dir
        # (local helpers like ceiling/kernels/impl/reference/rmsnorm_* that share
        # names across ops). Leave site-packages (triton/flashinfer/deep_gemm/torch)
        # loaded — re-importing partially-unloaded C extensions breaks them.
        for name in set(sys.modules) - prev_mods:
            mod = sys.modules.get(name)
            f = getattr(mod, "__file__", None) or ""
            if name == mod_name or f.startswith(ws + os.sep):
                del sys.modules[name]

    try:
        spec = importlib.util.spec_from_file_location(mod_name, spec_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        cleanup()  # don't leak cwd/sys.path/modules if the spec import itself fails
        raise

    return module, cleanup


# --------------------------------------------------------------------------- #
# Timing engine: launch overhead amortised via back-to-back enqueue
# --------------------------------------------------------------------------- #
def time_kernel(call_fn, n_batch, warmup, groups):
    for _ in range(warmup):
        call_fn()
    torch.cuda.synchronize()
    per_call_us = []
    for _ in range(groups):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_batch):
            call_fn()
        e.record()
        torch.cuda.synchronize()
        per_call_us.append(s.elapsed_time(e) * 1e3 / n_batch)  # ms -> us, /N
    return statistics.median(per_call_us)


def metrics(lat_us, flops, nbytes, dtype):
    t = lat_us * 1e-6
    mfu = (flops / t) / TC_PEAK[dtype] * 100 if flops else 0.0
    bw = (nbytes / t) / HBM_PEAK * 100 if nbytes else 0.0
    return mfu, bw


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


# --------------------------------------------------------------------------- #
# Run one op
# --------------------------------------------------------------------------- #
def run_op(op_id, smoke, n_batch, warmup, groups, verbose):
    """Returns (summary_dict, per_workload_rows)."""
    spec, cleanup = load_spec(op_id)
    try:
        dtype = spec.DTYPE
        fn = spec.candidate()
        wls = list(spec.workloads())
        if smoke and len(wls) > 3:
            wls = [wls[0], wls[len(wls) // 2], wls[-1]]

        rows = []
        if verbose:
            print(f"\n# op-{op_id}  {spec.NAME}  dtype={dtype}  kept={spec.KEPT}")
            print(f"{'workload':>16} {'axes':>22} {'lat_us':>11} "
                  f"{'bw_util%':>9} {'mfu%':>8} {'cosine':>9} {'pass':>5}")

        for wl in wls:
            wid = spec.workload_id(wl)
            inputs = spec.make_inputs(wl)

            # correctness (untimed)
            ref = spec.reference(inputs)
            out = spec.call(fn, inputs)
            if ref is not None:
                passed, cos = spec.check(out, ref, wl)
            else:
                passed, cos = True, float("nan")

            lat = time_kernel(lambda: spec.call(fn, inputs), n_batch, warmup, groups)
            mfu, bw = metrics(lat, spec.flops(wl), spec.bytes_moved(wl), dtype)

            rows.append({
                "op": op_id, "workload_id": wid, "axes": spec.axes_summary(wl),
                "latency_us": lat, "bw_util_pct": bw, "mfu_pct": mfu,
                "cosine": cos, "passed": passed,
            })
            if verbose:
                print(f"{wid:>16} {spec.axes_summary(wl):>22} {lat:>11.2f} "
                      f"{bw:>8.2f}% {mfu:>7.2f}% {cos:>9.5f} "
                      f"{'PASS' if passed else 'FAIL':>5}")
            del inputs, out, ref
            torch.cuda.empty_cache()

        lats = [r["latency_us"] for r in rows]
        passed_rows = [r for r in rows if r["passed"]]
        summary = {
            "op": op_id, "name": spec.NAME, "dtype": dtype,
            "geomean_us": geomean(lats),
            "peak_bw_pct": max((r["bw_util_pct"] for r in rows), default=0.0),
            "peak_mfu_pct": max((r["mfu_pct"] for r in rows), default=0.0),
            "n_pass": len(passed_rows), "n_total": len(rows),
        }
        if verbose:
            print(f"{'─' * 78}")
            print(f"geomean延迟 = {summary['geomean_us']:.2f}us   "
                  f"峰值BW = {summary['peak_bw_pct']:.1f}%   "
                  f"峰值MFU = {summary['peak_mfu_pct']:.2f}%   "
                  f"PASS {summary['n_pass']}/{summary['n_total']}")
        return summary, rows
    finally:
        cleanup()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Unified operator benchmark harness")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--op", help="run a single op id (see REGISTRY)")
    g.add_argument("--all", action="store_true", help="run every registered op")
    ap.add_argument("--smoke", action="store_true",
                    help="3 representative workloads/op (small/mid/large)")
    ap.add_argument("--n-batch", type=int, default=30,
                    help="back-to-back launches per timed group (launch amortise)")
    ap.add_argument("--warmup", type=int, default=25, help="untimed warmup calls")
    ap.add_argument("--groups", type=int, default=5, help="timed groups; median taken")
    ap.add_argument("--out", default=None, help="write per-workload rows to CSV")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    print(f"# device={torch.cuda.get_device_name(0)}  "
          f"n_batch={args.n_batch} warmup={args.warmup} groups={args.groups}"
          f"{'  [smoke]' if args.smoke else ''}")

    op_ids = list(REGISTRY) if args.all else [args.op]
    all_rows, summaries = [], []
    for op_id in op_ids:
        try:
            summary, rows = run_op(op_id, args.smoke, args.n_batch, args.warmup,
                                   args.groups, verbose=not args.all)
            summaries.append(summary)
            all_rows.extend(rows)
            if args.all:
                print(f"  op-{op_id:<7} {summary['name'][:30]:<30} "
                      f"geo={summary['geomean_us']:>9.2f}us  "
                      f"BW={summary['peak_bw_pct']:>5.1f}%  "
                      f"MFU={summary['peak_mfu_pct']:>6.2f}%  "
                      f"PASS {summary['n_pass']}/{summary['n_total']}")
        except Exception as ex:
            print(f"  op-{op_id:<7} ERROR: {type(ex).__name__}: {ex}")

    if args.all and summaries:
        print(f"\n{'═' * 86}\n{'op':>8} {'算子':>30} {'dtype':>6} "
              f"{'geo延迟':>11} {'峰值BW':>8} {'峰值MFU':>9} {'PASS':>8}")
        for s in summaries:
            print(f"{s['op']:>8} {s['name'][:30]:>30} {s['dtype']:>6} "
                  f"{s['geomean_us']:>9.1f}us {s['peak_bw_pct']:>6.1f}% "
                  f"{s['peak_mfu_pct']:>7.2f}% {s['n_pass']:>4}/{s['n_total']:<3}")

    if args.out and all_rows:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\n# wrote {len(all_rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
