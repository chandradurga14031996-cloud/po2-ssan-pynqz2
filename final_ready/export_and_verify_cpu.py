# ==============================================================================
# FINAL READY: Po2 INTEGER EXPORT, BIT-EXACT CPU EVALUATION & TEST VECTOR GEN
# Evaluates the trained best_ssan_po2_qat.pth checkpoint in:
#   (A) PyTorch Po2-QAT Mode (float scale)
#   (B) Pure Integer Bit-Exact Hardware Mode (exact RTL shifts, Q8.8, 0 floats!)
#
# Also calibrates DTC Early-Exit margin strictly on the Validation set (zero test
# leakage), exports model_classical_ssan_weights.hex + per-layer ROM hex files,
# and writes test vectors for Vivado xsim RTL bit-exact verification.
# ==============================================================================

import os
import sys
import json
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import label_binarize

FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(FINAL_DIR, "data")
MODEL_DIR = os.path.join(FINAL_DIR, "models")
RTL_DIR = os.path.join(FINAL_DIR, "rtl")
HEX_ROM_DIR = os.path.join(RTL_DIR, "hex_roms")
RESULTS_DIR = os.path.join(FINAL_DIR, "results")

for d in (RTL_DIR, HEX_ROM_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

sys.path.insert(0, FINAL_DIR)
from build_splits_and_train import (
    SSAN_Po2_Hardware, CLASS_NAMES, to_q4_4_int8,
    compute_po2_layer_shift, po2_quantize_per_layer
)


def int8_to_hex2(val):
    v = int(val) & 0xFF
    return f"{v:02X}"


def int32_to_hex8(val):
    v = int(val) & 0xFFFFFFFF
    return f"{v:08X}"


def arith_shift(arr, shift):
    """Arithmetic shift matching Verilog signed >>> / <<<."""
    if shift > 0:
        return arr >> shift
    elif shift < 0:
        return arr << (-shift)
    return arr


def extract_integer_params(model):
    """Extract exact Po2 INT8 weights, Q8.8 INT32 biases, and shift exponents."""
    layers = [
        ("c1", model.c1, "conv"),
        ("c2", model.c2, "conv"),
        ("ssa_q", model.ssa.q, "conv"),
        ("ssa_k", model.ssa.k, "conv"),
        ("ssa_v", model.ssa.v, "conv"),
        ("rr_proj", model.rr_proj, "linear"),
        ("fc_flat", model.fc_flat, "linear"),
        ("s1_head", model.s1_head, "linear"),
        ("s2_fc1", model.s2_fc1, "linear"),
        ("s2_fc2", model.s2_fc2, "linear"),
    ]

    params = {}
    all_weight_bytes = []

    for name, mod, kind in layers:
        raw_mod = mod.conv if kind == "conv" else mod.linear
        s = int(mod.po2_shift.item())
        w_q_float = po2_quantize_per_layer(raw_mod.weight.detach(), s)
        w_int8 = np.round(w_q_float.cpu().numpy() * (2.0 ** s)).astype(np.int8)
        b_q8 = np.round(raw_mod.bias.detach().cpu().numpy() * 256.0).astype(np.int32)

        params[f"{name}_w"] = w_int8
        params[f"{name}_b"] = b_q8
        params[f"{name}_shift"] = np.int32(s)

        for v in w_int8.flatten():
            all_weight_bytes.append(int8_to_hex2(v))

    return params, all_weight_bytes


def write_hex_files(params, all_weight_bytes):
    # Master Vivado $readmemh weight file (all Po2 INT8 weights)
    master_hex = os.path.join(MODEL_DIR, "model_classical_ssan_weights.hex")
    rtl_master_hex = os.path.join(RTL_DIR, "model_classical_ssan_weights.hex")
    for path in (master_hex, rtl_master_hex):
        with open(path, "w") as f:
            for b in all_weight_bytes:
                f.write(b + "\n")

    # Individual ROM hex files (weights in INT8 2-hex, biases in INT32 8-hex)
    layer_names = ["c1", "c2", "ssa_q", "ssa_k", "ssa_v", "rr_proj", "fc_flat", "s1_head", "s2_fc1", "s2_fc2"]
    for name in layer_names:
        w = params[f"{name}_w"].flatten()
        b = params[f"{name}_b"].flatten()
        with open(os.path.join(HEX_ROM_DIR, f"{name}_w.hex"), "w") as f:
            for v in w:
                f.write(int8_to_hex2(v) + "\n")
        with open(os.path.join(HEX_ROM_DIR, f"{name}_b.hex"), "w") as f:
            for v in b:
                f.write(int32_to_hex8(v) + "\n")

    return master_hex


def conv1d_pad_po2_int(x_int, w_int, b_q8, pad, shift_to_q8, is_binary_input=False):
    """
    Pure integer 1D convolution matching Verilog RTL bit-for-bit.
    Uses float64 BLAS matmul for exact integer products (all values << 2^53) then converts to int64.
    """
    N, C_in, L = x_int.shape
    C_out, _, K = w_int.shape
    if pad > 0:
        xp = np.pad(x_int.astype(np.float64), ((0, 0), (0, 0), (pad, pad)), mode='constant', constant_values=0.0)
    else:
        xp = x_int.astype(np.float64)

    # Reshape xp slices (N, L, C_in) @ (C_in, C_out) -> (N, L, C_out)
    out = np.zeros((N, C_out, L), dtype=np.float64)
    wf = w_int.astype(np.float64)
    for k in range(K):
        x_slice = xp[:, :, k:k + L].transpose(0, 2, 1)  # (N, L, C_in)
        out += np.matmul(x_slice, wf[:, :, k].T).transpose(0, 2, 1)

    out_i = np.round(out).astype(np.int64)
    return arith_shift(out_i, shift_to_q8) + b_q8.astype(np.int64)[None, :, None]


def linear_po2_int(x_int, w_int, b_q8, shift_to_q8):
    """Pure integer linear layer matching Verilog RTL bit-for-bit."""
    acc = np.round(x_int.astype(np.float64) @ w_int.astype(np.float64).T).astype(np.int64)
    return arith_shift(acc, shift_to_q8) + b_q8.astype(np.int64)[None, :]


def lif_step_int(mem, current_q8, thr=256):
    """Hardware-exact LIF step: mem = mem - (mem >> 3) + current; spk = (mem >= 256); mem -= spk*256."""
    mem = mem - (mem >> 3) + current_q8
    spk = (mem >= thr).astype(np.int64)
    mem = mem - spk * thr
    return spk, mem


def run_integer_ssan_batch(packets_q4_4, params, dtc_margin_q8=None):
    """
    Executes the EXACT integer arithmetic of the Verilog RTL across a batch of Q4.4 packets (N, 186).
    Returns: final_preds (N,), s1_early_preds (N,), s1_final_preds (N,), s2_logits (N, 4),
             timesteps_used (N,), early_exit_mask (N,)
    """
    N = packets_q4_4.shape[0]
    x_q = packets_q4_4[:, :180].astype(np.int64)[:, None, :]  # (N, 1, 180)
    rr_q = packets_q4_4[:, 180:186].astype(np.int64)          # (N, 6)

    # 1. Static Conv1 + MaxPool1(2)
    c1_out = conv1d_pad_po2_int(
        x_q, params["c1_w"], params["c1_b"], pad=2,
        shift_to_q8=4 + int(params["c1_shift"]) - 8
    )
    c1_map = np.maximum(c1_out[:, :, 0::2], c1_out[:, :, 1::2])  # (N, 16, 90)

    # 2. Static RR projector + ReLU
    rr_emb = linear_po2_int(
        rr_q, params["rr_proj_w"], params["rr_proj_b"],
        shift_to_q8=4 + int(params["rr_proj_shift"]) - 8
    )
    rr_emb = np.maximum(0, rr_emb)  # (N, 24)

    # Initialize LIF membrane potentials (Q8.8)
    m1 = np.zeros((N, 16, 90), dtype=np.int64)
    m2 = np.zeros((N, 24, 45), dtype=np.int64)
    mq = np.zeros((N, 16, 45), dtype=np.int64)
    mk = np.zeros((N, 16, 45), dtype=np.int64)
    mv = np.zeros((N, 24, 45), dtype=np.int64)
    mo = np.zeros((N, 24, 45), dtype=np.int64)

    morph_accum = np.zeros((N, 24, 9), dtype=np.int64)
    s1_early_logits = None

    for t in range(4):
        spk1, m1 = lif_step_int(m1, c1_map)
        c2_out = conv1d_pad_po2_int(
            spk1, params["c2_w"], params["c2_b"], pad=1,
            shift_to_q8=int(params["c2_shift"]) - 8
        )
        c2_map = np.maximum(c2_out[:, :, 0::2], c2_out[:, :, 1::2])  # (N, 24, 45)
        spk2, m2 = lif_step_int(m2, c2_map)

        # SSA Q, K, V
        q_cur = conv1d_pad_po2_int(spk2, params["ssa_q_w"], params["ssa_q_b"], pad=0, shift_to_q8=int(params["ssa_q_shift"]) - 8)
        k_cur = conv1d_pad_po2_int(spk2, params["ssa_k_w"], params["ssa_k_b"], pad=0, shift_to_q8=int(params["ssa_k_shift"]) - 8)
        v_cur = conv1d_pad_po2_int(spk2, params["ssa_v_w"], params["ssa_v_b"], pad=0, shift_to_q8=int(params["ssa_v_shift"]) - 8)

        sq, mq = lif_step_int(mq, q_cur)
        sk, mk = lif_step_int(mk, k_cur)
        sv, mv = lif_step_int(mv, v_cur)

        # Softmax-free attention: (N, 45, 16) @ (N, 16, 45) -> (N, 45, 45)
        attn = np.round(np.matmul(sq.transpose(0, 2, 1).astype(np.float64), sk.astype(np.float64))).astype(np.int64)
        # (N, 45, 45) @ (N, 45, 24) -> (N, 45, 24) -> (N, 24, 45)
        attn_v = np.round(np.matmul(attn.astype(np.float64), sv.transpose(0, 2, 1).astype(np.float64))).astype(np.int64).transpose(0, 2, 1)
        ssa_in = (attn_v << 1) + (spk2 << 8)
        ssa_spk, mo = lif_step_int(mo, ssa_in)

        # Sum-pool 5 steps -> (N, 24, 9)
        morph_accum += ssa_spk.reshape(N, 24, 9, 5).sum(axis=-1)

        if t == 1:
            # Early exit check at t=2 (divisor = 2*5 = 10 -> 256/10 ≈ 1638 >> 6)
            morph_e = (morph_accum * 1638) >> 6
            in_fc_e = np.concatenate([morph_e.reshape(N, 216), rr_emb], axis=1)
            h_e = np.maximum(0, linear_po2_int(in_fc_e, params["fc_flat_w"], params["fc_flat_b"], int(params["fc_flat_shift"])))
            fused_e = np.concatenate([h_e, rr_emb], axis=1)
            s1_early_logits = linear_po2_int(fused_e, params["s1_head_w"], params["s1_head_b"], int(params["s1_head_shift"]))

    # Final t=4 (divisor = 4*5 = 20 -> 256/20 ≈ 1638 >> 7)
    morph_f = (morph_accum * 1638) >> 7
    in_fc_f = np.concatenate([morph_f.reshape(N, 216), rr_emb], axis=1)
    h_f = np.maximum(0, linear_po2_int(in_fc_f, params["fc_flat_w"], params["fc_flat_b"], int(params["fc_flat_shift"])))
    fused_f = np.concatenate([h_f, rr_emb], axis=1)

    s1_final_logits = linear_po2_int(fused_f, params["s1_head_w"], params["s1_head_b"], int(params["s1_head_shift"]))
    h_s2 = np.maximum(0, linear_po2_int(fused_f, params["s2_fc1_w"], params["s2_fc1_b"], int(params["s2_fc1_shift"])))
    s2_logits = linear_po2_int(h_s2, params["s2_fc2_w"], params["s2_fc2_b"], int(params["s2_fc2_shift"]))

    s2_preds = np.argmax(s2_logits, axis=1)
    s1_early_preds = np.argmax(s1_early_logits, axis=1)
    s1_final_preds = np.argmax(s1_final_logits, axis=1)

    if dtc_margin_q8 is not None:
        early_exit_mask = (s1_early_logits[:, 0] - s1_early_logits[:, 1]) >= dtc_margin_q8
        final_preds = np.where(early_exit_mask, 0, s2_preds)
        timesteps_used = np.where(early_exit_mask, 2, 4)
    else:
        early_exit_mask = np.zeros(N, dtype=bool)
        final_preds = s2_preds
        timesteps_used = np.full(N, 4, dtype=np.int64)

    return final_preds, s1_early_preds, s1_final_preds, s2_logits, timesteps_used, early_exit_mask


def compute_detailed_metrics(y_true, y_pred, logits=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', labels=[0, 1, 2, 3]) * 100.0)

    total = int(np.sum(cm))
    per_class = {}
    aucs = {}
    if logits is not None:
        exp_l = np.exp((logits - np.max(logits, axis=1, keepdims=True)) / 256.0)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    else:
        probs, y_bin = None, None

    for i, cname in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
        f1_c = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        auc_v = float(roc_auc_score(y_bin[:, i], probs[:, i])) if probs is not None else None
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall_sensitivity": round(rec, 4),
            "specificity": round(spec, 4),
            "f1": round(f1_c, 4),
            "roc_auc": round(auc_v, 5) if auc_v is not None else None,
            "support": int(cm[i, :].sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn
        }
        aucs[cname] = auc_v

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro_auc": round(float(np.mean(list(aucs.values()))), 5) if probs is not None else None
    }


def main():
    ckpt_path = os.path.join(MODEL_DIR, "best_ssan_po2_qat.pth")
    split_path = os.path.join(DATA_DIR, "mitbih_70_10_20_splits.npz")
    test_hw_path = os.path.join(DATA_DIR, "test_dataset_q4_4.npz")

    print("[*] Loading trained Po2-QAT model & saved splits...", flush=True)
    model = SSAN_Po2_Hardware(T=4, early_exit_t=2, beta=0.875)
    model.fold_all_bn()
    model.set_qat(True)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()

    splits = np.load(split_path)
    test_hw = np.load(test_hw_path)

    # Extract exact Po2 integer weights & write hex files
    params, all_weight_bytes = extract_integer_params(model)
    master_hex = write_hex_files(params, all_weight_bytes)
    print(f"[+] Exported {len(all_weight_bytes):,} Po2 INT8 weights to '{master_hex}' and per-layer ROMs.", flush=True)

    # Calibrate DTC Early-Exit margin strictly on VALIDATION set (10,053 beats)
    val_packets = np.concatenate([to_q4_4_int8(splits["X_val"]), to_q4_4_int8(splits["rr_val"])], axis=1)
    y_val = splits["y_val"]

    _, _, _, val_logits_full, _, _ = run_integer_ssan_batch(val_packets, params, dtc_margin_q8=None)
    val_base_f1 = f1_score(y_val, np.argmax(val_logits_full, axis=1), average='macro') * 100.0
    val_base_acc = accuracy_score(y_val, np.argmax(val_logits_full, axis=1)) * 100.0

    best_margin = 512
    best_exit_rate = 0.0
    for margin in [256, 384, 512, 640, 768, 1024]:
        vp, _, _, _, vt, vmask = run_integer_ssan_batch(val_packets, params, dtc_margin_q8=margin)
        vf1 = f1_score(y_val, vp, average='macro') * 100.0
        vacc = accuracy_score(y_val, vp) * 100.0
        exit_pct = float(np.mean(vmask) * 100.0)
        # Keep margin that loses <= 0.05% F1 & Acc while maximizing early exit
        if vf1 >= val_base_f1 - 0.05 and vacc >= val_base_acc - 0.05 and exit_pct > best_exit_rate:
            best_margin = margin
            best_exit_rate = exit_pct

    print(f"[+] Validation DTC Calibration: margin = {best_margin} Q8.8 | Early-Exit Rate = {best_exit_rate:.2f}% | Val Base Acc={val_base_acc:.2f}% F1={val_base_f1:.2f}%", flush=True)
    params["dtc_margin_q8"] = np.int32(best_margin)

    # Save complete integer parameter archive
    np.savez(os.path.join(MODEL_DIR, "ssan_po2_int_params.npz"), **params)

    # Evaluate on Held-Out Test Set (20,114 beats) in chunked batches for cache efficiency
    test_packets = test_hw["hardware_packets"].astype(np.int64)
    y_test = test_hw["labels"]

    # 1. PyTorch Float-Po2 forward pass (chunked batch=1024)
    X_te_t = torch.from_numpy((test_packets[:, :180].astype(np.float32) / 16.0)).unsqueeze(1)
    r_te_t = torch.from_numpy((test_packets[:, 180:186].astype(np.float32) / 16.0))
    s2_pt_list = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(y_test), 1024):
            _, _, s2_b = model(X_te_t[i:i+1024], r_te_t[i:i+1024], return_both=True)
            s2_pt_list.append(s2_b.numpy())
    pt_time_ms = (time.perf_counter() - t0) * 1000.0 / len(y_test)
    s2_pt_np = np.concatenate(s2_pt_list, axis=0)
    pt_preds = np.argmax(s2_pt_np, axis=1)
    metrics_pt = compute_detailed_metrics(y_test, pt_preds, logits=s2_pt_np * 256.0)

    # 2. Pure Integer Bit-Exact Hardware Simulation (chunked batch=1024)
    int_preds_l, s1_e_l, s1_f_l, s2_l, t_used_l, exit_l = [], [], [], [], [], []
    t0 = time.perf_counter()
    for i in range(0, len(y_test), 1024):
        ip, se, sf, s2i, tu, em = run_integer_ssan_batch(test_packets[i:i+1024], params, dtc_margin_q8=best_margin)
        int_preds_l.append(ip); s1_e_l.append(se); s1_f_l.append(sf); s2_l.append(s2i); t_used_l.append(tu); exit_l.append(em)
    int_time_ms = (time.perf_counter() - t0) * 1000.0 / len(y_test)
    int_preds = np.concatenate(int_preds_l, axis=0)
    s1_early_int = np.concatenate(s1_e_l, axis=0)
    s1_final_int = np.concatenate(s1_f_l, axis=0)
    s2_int_logits = np.concatenate(s2_l, axis=0)
    t_used = np.concatenate(t_used_l, axis=0)
    exit_mask = np.concatenate(exit_l, axis=0)
    metrics_int = compute_detailed_metrics(y_test, int_preds, logits=s2_int_logits)

    # Also compute Stage-1 binary metrics (Normal=0 vs Abnormal=1)
    y_test_bin = (y_test != 0).astype(np.int64)
    s1_bin_pred = (~exit_mask).astype(np.int64)  # 0 if exited early as Normal, 1 if routed
    s1_cm = confusion_matrix(y_test_bin, s1_bin_pred, labels=[0, 1])
    s1_acc = float(accuracy_score(y_test_bin, s1_bin_pred) * 100.0)
    s1_f1_n = float(f1_score(y_test_bin, s1_bin_pred, pos_label=0) * 100.0)
    s1_f1_abn = float(f1_score(y_test_bin, s1_bin_pred, pos_label=1) * 100.0)

    # Full T=4 integer predictions directly from s2_int_logits (zero extra pass!)
    int_preds_full = np.argmax(s2_int_logits, axis=1)
    pt_vs_int_agreement = float(np.mean(pt_preds == int_preds_full) * 100.0)

    # Export 100 stratified test vectors (25 per class) for Vivado xsim RTL bit-exact verification
    rng = np.random.RandomState(123)
    vec_indices = []
    for cls in range(4):
        c_idx = np.where(y_test == cls)[0]
        chosen = rng.choice(c_idx, size=min(25, len(c_idx)), replace=False)
        vec_indices.extend(chosen.tolist())
    vec_indices = np.array(vec_indices, dtype=np.int64)

    with open(os.path.join(RTL_DIR, "test_vectors.hex"), "w") as f:
        for idx in vec_indices:
            for v in test_packets[idx]:
                f.write(int8_to_hex2(v) + "\n")

    with open(os.path.join(RTL_DIR, "expected_outputs.hex"), "w") as f:
        for idx in vec_indices:
            # Pack: pred_class (2 bits), exit_t (4 bits), early_exit (1 bit) -> 8-bit hex
            pred_c = int(int_preds[idx]) & 0x3
            tu = int(t_used[idx]) & 0xF
            ee = int(exit_mask[idx]) & 0x1
            packed = (ee << 6) | (tu << 2) | pred_c
            f.write(f"{packed:02X}\n")

    def verilog_s8(val):
        v = int(val)
        return f"-8'sd{-v}" if v < 0 else f"8'sd{v}"

    # Save exact RTL shift/margin parameters header for Verilog
    with open(os.path.join(RTL_DIR, "ssan_layer_params.vh"), "w") as f:
        f.write("// Auto-generated exact Po2 layer shift & DTC parameters\n")
        f.write(f"localparam signed [7:0] SH_C1     = {verilog_s8(4 + int(params['c1_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_C2     = {verilog_s8(int(params['c2_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_SSA_Q  = {verilog_s8(int(params['ssa_q_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_SSA_K  = {verilog_s8(int(params['ssa_k_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_SSA_V  = {verilog_s8(int(params['ssa_v_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_RR     = {verilog_s8(4 + int(params['rr_proj_shift']) - 8)};\n")
        f.write(f"localparam signed [7:0] SH_FC     = {verilog_s8(int(params['fc_flat_shift']))};\n")
        f.write(f"localparam signed [7:0] SH_S1     = {verilog_s8(int(params['s1_head_shift']))};\n")
        f.write(f"localparam signed [7:0] SH_S2_1   = {verilog_s8(int(params['s2_fc1_shift']))};\n")
        f.write(f"localparam signed [7:0] SH_S2_2   = {verilog_s8(int(params['s2_fc2_shift']))};\n")
        f.write(f"localparam signed [31:0] DTC_MARGIN_Q8 = 32'sd{best_margin};\n")

    results = {
        "total_parameters_folded": int(sum(params[k].size for k in params if k.endswith("_w") or k.endswith("_b"))),
        "total_weight_bytes_hex": len(all_weight_bytes),
        "test_beats_count": int(len(y_test)),
        "pytorch_po2_qat": metrics_pt,
        "cpu_integer_bitexact": metrics_int,
        "pytorch_vs_integer_agreement_pct": round(pt_vs_int_agreement, 4),
        "dtc_early_exit": {
            "margin_q8": int(best_margin),
            "early_exit_pct": round(float(np.mean(exit_mask) * 100.0), 2),
            "avg_timesteps": round(float(np.mean(t_used)), 3),
            "routed_to_stage2_pct": round(float(np.mean(~exit_mask) * 100.0), 2),
            "stage1_gate_acc": round(s1_acc, 4),
            "stage1_gate_f1_normal": round(s1_f1_n, 4),
            "stage1_gate_f1_abnormal": round(s1_f1_abn, 4),
            "stage1_gate_cm": s1_cm.tolist(),
        },
        "cpu_latency_ms_per_beat_pytorch": round(pt_time_ms, 5),
        "cpu_latency_ms_per_beat_integer": round(int_time_ms, 5),
        "xsim_test_vector_count": int(len(vec_indices)),
        "xsim_test_indices": vec_indices.tolist(),
    }

    with open(os.path.join(RESULTS_DIR, "cpu_evaluation_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 92)
    print("CPU BIT-EXACT Po2 INTEGER EVALUATION ON HELD-OUT TEST SET (20,114 BEATS)")
    print("=" * 92)
    print(f"PyTorch vs Integer Agreement : {pt_vs_int_agreement:.2f}%")
    print(f"Overall Accuracy             : {metrics_int['accuracy']:.2f}% (Base Paper: 99.02%)")
    print(f"Macro F1-Score               : {metrics_int['macro_f1']:.2f}% (Base Paper: 91.10%)")
    print(f"DTC Avg Timesteps            : {results['dtc_early_exit']['avg_timesteps']}/4 ({results['dtc_early_exit']['early_exit_pct']}% early exit)")
    for c in CLASS_NAMES:
        m = metrics_int["per_class"][c]
        print(f"  {c:8s} -> Prec: {m['precision']:6.2f}% | Rec: {m['recall_sensitivity']:6.2f}% | Spec: {m['specificity']:6.2f}% | F1: {m['f1']:6.2f}% | AUC: {m['roc_auc']:.4f}")
    print("=" * 92)


if __name__ == "__main__":
    main()
