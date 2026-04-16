#!/usr/bin/env python3
import argparse
import csv
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from utils_flowers102 import prepare_for_model, get_data_loader, get_norm


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark GPU inference on Flowers102/ImageNet with optional CPU core binding.")
    parser.add_argument("--dataset", default="flowers102", choices=["flowers102", "imagenet"])
    parser.add_argument("--network", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=512)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--measure_steps", type=int, default=20)
    parser.add_argument("--min_measure_seconds", type=float, default=60.0)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output_dir", default="benchmark_results")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader worker count. Default: inferred from cpu_cores.")
    parser.add_argument("--cpu_cores", type=int, default=None, help="Restrict process to this many CPU cores.")
    parser.add_argument("--cpu_core_offset", type=int, default=0, help="Starting CPU core index when cpu_cores is set.")
    parser.add_argument("--torch_interop_threads", type=int, default=1)
    parser.add_argument("--pin_memory", action="store_true", default=False)
    return parser.parse_args()


def set_cpu_controls(args):
    info = {
        "cpu_affinity": None,
        "cpu_cores": args.cpu_cores,
        "cpu_core_offset": args.cpu_core_offset,
        "omp_num_threads": None,
        "mkl_num_threads": None,
        "torch_num_threads": None,
        "torch_num_interop_threads": None,
    }

    if args.cpu_cores is None:
        return info

    total_cpus = os.cpu_count() or 1
    start = max(0, args.cpu_core_offset)
    end = start + args.cpu_cores
    if end > total_cpus:
        raise ValueError(f"Requested CPU range {start}-{end-1}, but system only has {total_cpus} CPUs")

    core_ids = list(range(start, end))
    affinity_str = ",".join(str(x) for x in core_ids)

    try:
        os.sched_setaffinity(0, set(core_ids))
    except AttributeError:
        print("[WARN] os.sched_setaffinity not available on this platform", file=sys.stderr)

    os.environ["OMP_NUM_THREADS"] = str(args.cpu_cores)
    os.environ["MKL_NUM_THREADS"] = str(args.cpu_cores)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.cpu_cores)
    os.environ["NUMEXPR_NUM_THREADS"] = str(args.cpu_cores)

    torch.set_num_threads(args.cpu_cores)
    try:
        torch.set_num_interop_threads(max(1, args.torch_interop_threads))
        info["torch_num_interop_threads"] = max(1, args.torch_interop_threads)
    except RuntimeError:
        info["torch_num_interop_threads"] = "unchanged"

    info["cpu_affinity"] = affinity_str
    info["omp_num_threads"] = os.environ["OMP_NUM_THREADS"]
    info["mkl_num_threads"] = os.environ["MKL_NUM_THREADS"]
    info["torch_num_threads"] = args.cpu_cores
    return info


def infer_num_workers(args):
    if args.num_workers is not None:
        return max(0, args.num_workers)
    if args.cpu_cores is None:
        return min(4, os.cpu_count() or 1)
    if args.cpu_cores <= 2:
        return 0
    return min(4, max(1, args.cpu_cores - 1))


def start_nvidia_smi_sampler(gpu_idx, stop_event, records, interval=0.1):
    query = "power.draw,utilization.gpu,memory.used"
    cmd = [
        "nvidia-smi",
        f"--id={gpu_idx}",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
        f"--loop-ms={int(interval * 1000)}",
    ]

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except FileNotFoundError:
        return None

    def _reader():
        while not stop_event.is_set():
            line = proc.stdout.readline()
            if not line:
                break
            try:
                p, u, m = [float(x.strip()) for x in line.strip().split(",")]
                records.append((time.time(), p, u, m))
            except Exception:
                continue

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return proc, thread


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def average_or_none(values):
    return sum(values) / len(values) if values else None


def sample_slice(records, t0, t1):
    sliced = [r for r in records if t0 <= r[0] <= t1]
    if not sliced and records:
        # fallback: nearest sample in time window neighborhood
        sliced = records[-1:]
    return sliced


def main():
    args = parse_args()
    cpu_info = set_cpu_controls(args)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    print("Using device:", device)
    if cpu_info["cpu_affinity"] is not None:
        print(f"[INFO] CPU affinity: {cpu_info['cpu_affinity']}")
        print(f"[INFO] OMP_NUM_THREADS={cpu_info['omp_num_threads']} MKL_NUM_THREADS={cpu_info['mkl_num_threads']}")
        print(f"[INFO] torch_num_threads={cpu_info['torch_num_threads']} torch_num_interop_threads={cpu_info['torch_num_interop_threads']}")

    torch.manual_seed(args.seed)

    model = prepare_for_model(args, device).to(device)
    model.eval()
    preprocess, _ = get_norm(args.dataset)

    num_workers = infer_num_workers(args)
    loader = get_data_loader(
        args.dataset,
        batch_size=args.batch_size,
        test=True,
        max_samples=args.max_samples,
        seed=args.seed,
        num_workers=num_workers,
    )
    print(f"[INFO] num_workers={num_workers}")

    stop_event = threading.Event()
    nv_records = []
    sampler = start_nvidia_smi_sampler(args.gpu, stop_event, nv_records, interval=0.1)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    batch_rows = []

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    data_iter = iter(loader)
    global_batch_idx = 0

    try:
        # warmup
        for _ in range(args.warmup_steps):
            try:
                x_batch, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x_batch, _ = next(data_iter)

            x_batch = x_batch.to(device, non_blocking=args.pin_memory)
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(preprocess(x_batch))
            sync()
            t1 = time.perf_counter()
            print(f"[warmup] batch={global_batch_idx} bs={x_batch.size(0)} latency_ms={(t1 - t0) * 1000:.3f}")
            global_batch_idx += 1

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        measured = 0
        measure_start_wall = time.perf_counter()

        while True:
            enough_steps = measured >= args.measure_steps
            enough_time = (time.perf_counter() - measure_start_wall) >= args.min_measure_seconds
            if enough_steps and enough_time:
                break

            try:
                x_batch, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x_batch, _ = next(data_iter)

            x_batch = x_batch.to(device, non_blocking=args.pin_memory)
            sync()
            t0_perf = time.perf_counter()
            t0_wall = time.time()
            with torch.no_grad():
                _ = model(preprocess(x_batch))
            sync()
            t1_perf = time.perf_counter()
            t1_wall = time.time()

            latency_ms = (t1_perf - t0_perf) * 1000.0
            throughput = x_batch.size(0) / max(1e-9, (t1_perf - t0_perf))
            recs = sample_slice(nv_records, t0_wall, t1_wall)

            powers = [r[1] for r in recs]
            utils = [r[2] for r in recs]
            mems = [r[3] for r in recs]

            row = {
                "batch_index": global_batch_idx,
                "batch_size": int(x_batch.size(0)),
                "latency_ms": latency_ms,
                "throughput_img_s": throughput,
                "gpu_power_w_avg": average_or_none(powers),
                "gpu_power_w_peak": max(powers) if powers else None,
                "gpu_util_avg": average_or_none(utils),
                "gpu_mem_used_mb_avg": average_or_none(mems),
                "gpu_mem_used_mb_peak": max(mems) if mems else None,
            }
            batch_rows.append(row)
            print(
                f"[measure] batch={global_batch_idx} bs={x_batch.size(0)} latency_ms={latency_ms:.3f} "
                f"throughput={throughput:.2f} img/s power_avg={row['gpu_power_w_avg'] if row['gpu_power_w_avg'] is not None else float('nan'):.2f}W "
                f"power_peak={row['gpu_power_w_peak'] if row['gpu_power_w_peak'] is not None else float('nan'):.2f}W "
                f"mem_peak={row['gpu_mem_used_mb_peak'] if row['gpu_mem_used_mb_peak'] is not None else float('nan'):.2f}MB"
            )
            measured += 1
            global_batch_idx += 1

    finally:
        stop_event.set()
        if sampler is not None:
            proc, thread = sampler
            proc.terminate()
            thread.join(timeout=1)

    latencies = [r["latency_ms"] for r in batch_rows]
    throughputs = [r["throughput_img_s"] for r in batch_rows]
    p_avgs = [r["gpu_power_w_avg"] for r in batch_rows if r["gpu_power_w_avg"] is not None]
    p_peaks = [r["gpu_power_w_peak"] for r in batch_rows if r["gpu_power_w_peak"] is not None]
    u_avgs = [r["gpu_util_avg"] for r in batch_rows if r["gpu_util_avg"] is not None]
    m_avgs = [r["gpu_mem_used_mb_avg"] for r in batch_rows if r["gpu_mem_used_mb_avg"] is not None]
    m_peaks = [r["gpu_mem_used_mb_peak"] for r in batch_rows if r["gpu_mem_used_mb_peak"] is not None]

    peak_torch_mem_mb = None
    if device.type == "cuda":
        peak_torch_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    total_measure_seconds = sum(x / 1000.0 for x in latencies)

    summary = {
        "model": args.network,
        "dataset": args.dataset,
        "batch_size": args.batch_size,
        "max_samples": args.max_samples,
        "warmup_steps": args.warmup_steps,
        "measured_steps": len(batch_rows),
        "min_measure_seconds": args.min_measure_seconds,
        "total_measure_seconds": total_measure_seconds,
        "latency_ms_avg": average_or_none(latencies),
        "latency_ms_p50": percentile(latencies, 0.50),
        "latency_ms_p90": percentile(latencies, 0.90),
        "latency_ms_p95": percentile(latencies, 0.95),
        "throughput_img_s_avg": average_or_none(throughputs),
        "gpu_power_w_avg": average_or_none(p_avgs),
        "gpu_power_w_peak": max(p_peaks) if p_peaks else None,
        "gpu_util_avg": average_or_none(u_avgs),
        "gpu_mem_used_mb_avg": average_or_none(m_avgs),
        "gpu_mem_used_mb_peak": max(m_peaks) if m_peaks else None,
        "peak_torch_mem_mb": peak_torch_mem_mb,
        "device": str(device),
        "cpu_affinity": cpu_info["cpu_affinity"],
        "cpu_cores": args.cpu_cores,
        "cpu_core_offset": args.cpu_core_offset,
        "num_workers": num_workers,
        "omp_num_threads": cpu_info["omp_num_threads"],
        "mkl_num_threads": cpu_info["mkl_num_threads"],
        "torch_num_threads": cpu_info["torch_num_threads"],
        "torch_num_interop_threads": cpu_info["torch_num_interop_threads"],
    }

    stem = f"{args.dataset}_{args.network}_bs{args.batch_size}"
    batches_path = Path(args.output_dir) / f"{stem}_batches.csv"
    summary_path = Path(args.output_dir) / f"{stem}_summary.csv"

    with batches_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(batch_rows[0].keys()) if batch_rows else [])
        if batch_rows:
            writer.writeheader()
            writer.writerows(batch_rows)

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("\n===== SUMMARY =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nSaved batch metrics to: {batches_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
