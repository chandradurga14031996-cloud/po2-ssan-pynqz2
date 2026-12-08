"""
Reproducible ablation and sensitivity evaluation on the frozen Po2-SSAN integer
and PyTorch checkpoints over all 20,114 held-out MIT-BIH test beats.
"""

import json
import os
import sys
import numpy as np

FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(FINAL_DIR, "data")
MODEL_DIR = os.path.join(FINAL_DIR, "models")
RESULTS_DIR = os.path.join(FINAL_DIR, "results")

sys.path.insert(0, FINAL_DIR)
from export_and_verify_cpu import (
    arith_shift,
    compute_detailed_metrics,
    conv1d_pad_po2_int,
    lif_step_int,
    linear_po2_int,
    run_integer_ssan_batch,
)

EARLY_CYCLES = 135300
FULL_CYCLES = 255622


def run_integer_ablation_variant(
    packets_q4_4,
    params,
    dtc_margin_q8=None,
    zero_rr=False,
    zero_ssa_attn=False,
    max_t=4,
):
    N = packets_q4_4.shape[0]
    x_q = packets_q4_4[:, :180].astype(np.int64)[:, None, :]
    rr_q = np.zeros((N, 6), dtype=np.int64) if zero_rr else packets_q4_4[:, 180:186].astype(np.int64)

    c1_out = conv1d_pad_po2_int(
        x_q, params["c1_w"], params["c1_b"], pad=2,
        shift_to_q8=4 + int(params["c1_shift"]) - 8,
    )
    c1_map = np.maximum(c1_out[:, :, 0::2], c1_out[:, :, 1::2])

    if zero_rr:
        rr_emb = np.zeros((N, 24), dtype=np.int64)
    else:
        rr_emb = np.maximum(
            0,
            linear_po2_int(
                rr_q, params["rr_proj_w"], params["rr_proj_b"],
                shift_to_q8=4 + int(params["rr_proj_shift"]) - 8,
            ),
        )

    m1 = np.zeros((N, 16, 90), dtype=np.int64)
    m2 = np.zeros((N, 24, 45), dtype=np.int64)
    mq = np.zeros((N, 16, 45), dtype=np.int64)
    mk = np.zeros((N, 16, 45), dtype=np.int64)
    mv = np.zeros((N, 24, 45), dtype=np.int64)
    mo = np.zeros((N, 24, 45), dtype=np.int64)

    morph_accum = np.zeros((N, 24, 9), dtype=np.int64)
    s1_early_logits = None

    for t in range(max_t):
        spk1, m1 = lif_step_int(m1, c1_map)
        c2_out = conv1d_pad_po2_int(
            spk1, params["c2_w"], params["c2_b"], pad=1,
            shift_to_q8=int(params["c2_shift"]) - 8,
        )
        c2_map = np.maximum(c2_out[:, :, 0::2], c2_out[:, :, 1::2])
        spk2, m2 = lif_step_int(m2, c2_map)

        if zero_ssa_attn:
            ssa_in = spk2 << 8
        else:
            q_cur = conv1d_pad_po2_int(spk2, params["ssa_q_w"], params["ssa_q_b"], pad=0, shift_to_q8=int(params["ssa_q_shift"]) - 8)
            k_cur = conv1d_pad_po2_int(spk2, params["ssa_k_w"], params["ssa_k_b"], pad=0, shift_to_q8=int(params["ssa_k_shift"]) - 8)
            v_cur = conv1d_pad_po2_int(spk2, params["ssa_v_w"], params["ssa_v_b"], pad=0, shift_to_q8=int(params["ssa_v_shift"]) - 8)

            sq, mq = lif_step_int(mq, q_cur)
            sk, mk = lif_step_int(mk, k_cur)
            sv, mv = lif_step_int(mv, v_cur)

            attn = np.round(np.matmul(sq.transpose(0, 2, 1).astype(np.float64), sk.astype(np.float64))).astype(np.int64)
            attn_v = np.round(np.matmul(attn.astype(np.float64), sv.transpose(0, 2, 1).astype(np.float64))).astype(np.int64).transpose(0, 2, 1)
            ssa_in = (attn_v << 1) + (spk2 << 8)

        ssa_spk, mo = lif_step_int(mo, ssa_in)
        morph_accum += ssa_spk.reshape(N, 24, 9, 5).sum(axis=-1)

        if t == 1:
            morph_e = (morph_accum * 1638) >> 6
            in_fc_e = np.concatenate([morph_e.reshape(N, 216), rr_emb], axis=1)
            h_e = np.maximum(0, linear_po2_int(in_fc_e, params["fc_flat_w"], params["fc_flat_b"], int(params["fc_flat_shift"])))
            fused_e = np.concatenate([h_e, rr_emb], axis=1)
            s1_early_logits = linear_po2_int(fused_e, params["s1_head_w"], params["s1_head_b"], int(params["s1_head_shift"]))

    if max_t == 2:
        morph_f = (morph_accum * 1638) >> 6
    elif max_t == 4:
        morph_f = (morph_accum * 1638) >> 7
    else:
        raise ValueError(f"Unsupported max_t={max_t}")

    in_fc_f = np.concatenate([morph_f.reshape(N, 216), rr_emb], axis=1)
    h_f = np.maximum(0, linear_po2_int(in_fc_f, params["fc_flat_w"], params["fc_flat_b"], int(params["fc_flat_shift"])))
    fused_f = np.concatenate([h_f, rr_emb], axis=1)
    h_s2 = np.maximum(0, linear_po2_int(fused_f, params["s2_fc1_w"], params["s2_fc1_b"], int(params["s2_fc1_shift"])))
    s2_logits = linear_po2_int(h_s2, params["s2_fc2_w"], params["s2_fc2_b"], int(params["s2_fc2_shift"]))
    s2_preds = np.argmax(s2_logits, axis=1)

    if dtc_margin_q8 is not None and s1_early_logits is not None:
        ee_mask = (s1_early_logits[:, 0] - s1_early_logits[:, 1]) >= dtc_margin_q8
        final_preds = np.where(ee_mask, 0, s2_preds)
    else:
        ee_mask = np.zeros(N, dtype=bool)
        final_preds = s2_preds

    return final_preds, s2_logits, ee_mask


def eval_variant(name, packets, y_true, params, **kwargs):
    preds_l, logits_l, ee_l = [], [], []
    for i in range(0, len(y_true), 1024):
        p, l, e = run_integer_ablation_variant(packets[i:i+1024], params, **kwargs)
        preds_l.append(p)
        logits_l.append(l)
        ee_l.append(e)
    preds = np.concatenate(preds_l)
    logits = np.concatenate(logits_l)
    ee = np.concatenate(ee_l)
    m = compute_detailed_metrics(y_true, preds, logits=logits)
    ee_count = int(np.sum(ee))
    ee_pct = float(ee_count / len(y_true) * 100.0)
    abn_misses = int(np.sum(ee & (y_true != 0)))
    max_t = kwargs.get("max_t", 4)
    if max_t == 2:
        w_cyc = EARLY_CYCLES
    else:
        w_cyc = (ee_count * EARLY_CYCLES + (len(y_true) - ee_count) * FULL_CYCLES) / len(y_true)
    row = {
        "variant": name,
        "accuracy": round(m["accuracy"], 2),
        "macro_f1": round(m["macro_f1"], 2),
        "normal_f1": round(m["per_class"]["Normal"]["f1"], 2),
        "sveb_f1": round(m["per_class"]["SVEB"]["f1"], 2),
        "veb_f1": round(m["per_class"]["VEB"]["f1"], 2),
        "fusion_f1": round(m["per_class"]["Fusion"]["f1"], 2),
        "early_exit_count": ee_count,
        "early_exit_pct": round(ee_pct, 2),
        "stage1_abn_misses": abn_misses,
        "weighted_cycles": round(w_cyc, 1),
        "core_latency_ms": round(w_cyc / 1e5, 4),
    }
    print(f"{name:34s} | Acc={row['accuracy']:6.2f}% | MF1={row['macro_f1']:6.2f}% | S={row['sveb_f1']:5.2f} V={row['veb_f1']:5.2f} F={row['fusion_f1']:5.2f} | EE={row['early_exit_pct']:6.2f}% ({abn_misses} miss) | cyc={row['weighted_cycles']:,.1f}")
    return row


def main():
    params = dict(np.load(os.path.join(MODEL_DIR, "ssan_po2_int_params.npz")))
    test_hw = np.load(os.path.join(DATA_DIR, "test_dataset_q4_4.npz"))
    packets = test_hw["hardware_packets"].astype(np.int64)
    y_test = test_hw["labels"].astype(np.int64)

    out = []
    out.append(eval_variant("DTC Margin 128 (0.5 Q8.8)", packets, y_test, params, dtc_margin_q8=128))
    out.append(eval_variant("DTC Margin 256 (1.0 Q8.8, Deployed)", packets, y_test, params, dtc_margin_q8=256))
    out.append(eval_variant("DTC Margin 384 (1.5 Q8.8)", packets, y_test, params, dtc_margin_q8=384))
    out.append(eval_variant("DTC Margin 512 (2.0 Q8.8)", packets, y_test, params, dtc_margin_q8=512))
    out.append(eval_variant("No-DTC (Always Full t=4)", packets, y_test, params, dtc_margin_q8=None, max_t=4))
    out.append(eval_variant("Always t=2 (Stage-2 Head on t=2)", packets, y_test, params, dtc_margin_q8=None, max_t=2))
    out.append(eval_variant("Bypass SSA Attention (t=4 Skip)", packets, y_test, params, dtc_margin_q8=None, max_t=4, zero_ssa_attn=True))
    out.append(eval_variant("Bypass RR Features (t=4 Zero-RR)", packets, y_test, params, dtc_margin_q8=None, max_t=4, zero_rr=True))

    out_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[+] Saved real ablation JSON to {out_path}")


if __name__ == "__main__":
    main()
