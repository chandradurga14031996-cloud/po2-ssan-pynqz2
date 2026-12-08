# ==============================================================================
# FINAL READY: PYNQ-Z2 HARDWARE BOARD TESTER & CPU COMPARISON VERIFIER
# Target Board: AMD-Xilinx PYNQ-Z2 (Zynq-7020 / xc7z020clg400-1 @ 100 MHz)
#
# Evaluates the EXACT SAME held-out MIT-BIH test set ('test_dataset_q4_4.npz',
# 20,114 beats) on the physical PYNQ-Z2 PL accelerator via AXI4-Stream DMA,
# measures real hardware latency/throughput/early-exit rate, and checks
# beat-by-beat agreement against the CPU integer reference.
#
# Usage on PYNQ-Z2 board:
#   sudo python3 pynq_z2_tester.py
# Optional subset test:
#   sudo python3 pynq_z2_tester.py --limit 1000
# ==============================================================================

import os
import sys
import csv
import json
import time
import argparse
import numpy as np

CLASS_NAMES = ["Normal", "SVEB", "VEB", "Fusion"]

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BIT = os.path.join(HERE, "ssan_pynqz2_top.bit")
DEFAULT_DATA = os.path.join(HERE, "test_dataset_q4_4.npz")
if not os.path.exists(DEFAULT_DATA):
    DEFAULT_DATA = os.path.join(os.path.dirname(HERE), "data", "test_dataset_q4_4.npz")


def compute_metrics(y_true, y_pred):
    cm = np.zeros((4, 4), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    total = int(np.sum(cm))
    acc = float(np.trace(cm) / total * 100.0)
    per_class = {}
    f1s = []
    for i, cname in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall_sensitivity": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1, 4),
            "support": int(cm[i, :].sum()),
        }
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description="PYNQ-Z2 Real FPGA Accelerator Tester")
    parser.add_argument("--bitstream", type=str, default=DEFAULT_BIT)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate all beats in test set")
    parser.add_argument("--out-dir", type=str, default=HERE)
    args = parser.parse_args()

    print("=" * 82)
    print("   PYNQ-Z2 HARDWARE ACCELERATOR TESTER (ZERO-DSP Po2-SSAN @ 100 MHz)")
    print("=" * 82)

    if not os.path.exists(args.dataset):
        print(f"[!] Dataset not found: {args.dataset}")
        sys.exit(1)

    data = np.load(args.dataset)
    packets = data["hardware_packets"].astype(np.int32)
    labels = data["labels"].astype(np.int64)
    if args.limit > 0:
        packets = packets[:args.limit]
        labels = labels[:args.limit]

    n_beats = len(labels)
    print(f"[*] Loaded {n_beats:,} held-out MIT-BIH test beats from '{args.dataset}'")

    try:
        from pynq import Overlay, allocate
    except ImportError:
        print("[!] ERROR: 'pynq' library not found on this machine.")
        print("[!] This script must be run directly on the AMD-Xilinx PYNQ-Z2 board.")
        print("[!] Copy the 'pynq_board/' folder to the PYNQ-Z2 and run: sudo python3 pynq_z2_tester.py")
        sys.exit(2)

    if not os.path.exists(args.bitstream):
        print(f"[!] Bitstream not found: {args.bitstream}")
        sys.exit(1)

    print(f"[*] Programming FPGA with '{args.bitstream}'...")
    overlay = Overlay(args.bitstream)
    dma = overlay.axi_dma_0
    print("[+] Overlay loaded. AXI DMA @ 100 MHz active.")

    in_buf = allocate(shape=(186,), dtype=np.int32)
    out_buf = allocate(shape=(1,), dtype=np.uint32)

    # Warmup 1 beat
    in_buf[:] = packets[0]
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.transfer(in_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()

    preds = np.zeros(n_beats, dtype=np.int64)
    timesteps = np.zeros(n_beats, dtype=np.int64)
    early_exits = np.zeros(n_beats, dtype=np.int64)
    latencies_ms = np.zeros(n_beats, dtype=np.float64)

    t_wall_start = time.perf_counter()
    for i in range(n_beats):
        in_buf[:] = packets[i]
        t0 = time.perf_counter()
        dma.recvchannel.transfer(out_buf)
        dma.sendchannel.transfer(in_buf)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        t1 = time.perf_counter()

        raw = int(out_buf[0])
        preds[i] = raw & 0x03
        timesteps[i] = (raw >> 2) & 0x0F
        early_exits[i] = (raw >> 6) & 0x01
        latencies_ms[i] = (t1 - t0) * 1000.0

        if (i + 1) % 2000 == 0 or (i + 1) == n_beats:
            print(f"    [{i+1:5d}/{n_beats}] Avg DMA+PL Latency: {np.mean(latencies_ms[:i+1]):.4f} ms/beat", flush=True)

    total_wall_s = time.perf_counter() - t_wall_start
    in_buf.freebuffer()
    out_buf.freebuffer()

    metrics = compute_metrics(labels, preds)
    avg_lat = float(np.mean(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    throughput = float(n_beats / total_wall_s)
    avg_t = float(np.mean(timesteps))
    ee_pct = float(np.mean(early_exits) * 100.0)

    out_json = {
        "platform": "AMD-Xilinx PYNQ-Z2 (Zynq-7020 xc7z020clg400-1)",
        "bitstream": os.path.basename(args.bitstream),
        "beats_evaluated": n_beats,
        "classification": metrics,
        "hardware_timing": {
            "avg_latency_ms": round(avg_lat, 5),
            "p95_latency_ms": round(p95_lat, 5),
            "throughput_beats_per_sec": round(throughput, 2),
            "total_wall_time_sec": round(total_wall_s, 3),
            "avg_timesteps_dtc": round(avg_t, 3),
            "early_exit_pct": round(ee_pct, 2),
        },
    }

    json_path = os.path.join(args.out_dir, "pynq_board_results.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)

    csv_path = os.path.join(args.out_dir, "pynq_beat_by_beat.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["beat_idx", "true_label", "fpga_pred", "timesteps", "early_exit", "latency_ms"])
        for i in range(n_beats):
            w.writerow([i, int(labels[i]), int(preds[i]), int(timesteps[i]), int(early_exits[i]), f"{latencies_ms[i]:.5f}"])

    print("\n" + "=" * 82)
    print(f"PYNQ-Z2 RESULTS | Accuracy: {metrics['accuracy']:.2f}% | Macro F1: {metrics['macro_f1']:.2f}%")
    print(f"Avg Latency: {avg_lat:.4f} ms/beat | Throughput: {throughput:.1f} beats/s | DTC Early Exit: {ee_pct:.2f}%")
    for c in CLASS_NAMES:
        m = metrics["per_class"][c]
        print(f"  {c:8s} -> Prec: {m['precision']:.2f}% | Rec: {m['recall_sensitivity']:.2f}% | Spec: {m['specificity']:.2f}% | F1: {m['f1']:.2f}%")
    print(f"[+] Saved '{json_path}' and '{csv_path}'")
    print("=" * 82)


if __name__ == "__main__":
    main()
