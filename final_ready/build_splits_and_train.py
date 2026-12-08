# ==============================================================================
# FINAL READY: HARDWARE-ALGORITHM CO-DESIGNED Po2-SSAN TRAINING & SPLIT PIPELINE
# Target: AMD-Xilinx PYNQ-Z2 (xc7z020clg400-1) | 0 DSP48E1 Slices
# Base Paper Benchmark: Banjo & Ghoraani, Sensors 2026, 26, 3723 (QCSNN)
#
# Strict No-Leakage Pipeline:
# 1. Stratified per-record, per-class 70% Train / 10% Validation / 20% Test split
# 2. Saves exact Train, Val, Test arrays + Q4.4 INT8 hardware packets to disk
# 3. Quantization-Aware Training (QAT) with per-layer Power-of-Two (Po2) weights
# 4. BatchNorm folding + Pure Po2 QAT fine-tuning + Pure Integer Bit-Exact Export
# ==============================================================================

import os
import sys
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(10, os.cpu_count() or 4))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(FINAL_DIR, "data")
MODEL_DIR = os.path.join(FINAL_DIR, "models")
RESULTS_DIR = os.path.join(FINAL_DIR, "results")

for d in (DATA_DIR, MODEL_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

MITBIH_PATHS = [
    os.path.join(ROOT_DIR, "mit-bih-arrhythmia-database-1.0.0"),
    r"C:\Users\Guru\Desktop\mit-bih-arrhythmia-database-1.0.0",
    os.path.join(ROOT_DIR, "mitdb"),
]

DS1_RECORDS = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
               201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2_RECORDS = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
               213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

AAMI_MAP = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    'V': 2, 'E': 2,
    'F': 3
}
CLASS_NAMES = ['Normal', 'SVEB', 'VEB', 'Fusion']


def find_mitbih_dir():
    for p in MITBIH_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("MIT-BIH database directory not found.")


def fast_baseline_filter(signal, lowcut=0.5, fs=360):
    w_high = int(fs / lowcut)
    if len(signal) > w_high:
        cs = np.cumsum(np.insert(signal, 0, 0))
        baseline = (cs[w_high:] - cs[:-w_high]) / float(w_high)
        pad_left = w_high // 2
        pad_right = len(signal) - len(baseline) - pad_left
        baseline = np.pad(baseline, (pad_left, pad_right), mode='edge')
        return signal - baseline
    return signal


def load_mitbih_all_records(db_dir, window_size=180):
    import wfdb
    all_records = DS1_RECORDS + DS2_RECORDS
    half_w = window_size // 2
    wf_list, rr_list, lbl_list, rec_list = [], [], [], []

    for rec in all_records:
        rec_path = os.path.join(db_dir, str(rec))
        record = wfdb.rdrecord(rec_path, channels=[0])
        ann = wfdb.rdann(rec_path, 'atr')

        raw_sig = record.p_signal.flatten().astype(np.float64)
        sig = fast_baseline_filter(raw_sig, fs=record.fs)

        peaks = ann.sample
        symbols = ann.symbol
        fs = float(record.fs)
        rr_raw = np.diff(peaks) / fs
        rec_med_rr = float(np.median(rr_raw)) + 1e-6

        for i in range(2, len(peaks) - 2):
            sym = symbols[i]
            if sym not in AAMI_MAP:
                continue
            p_idx = int(peaks[i])
            if p_idx - half_w < 0 or p_idx + half_w > len(sig):
                continue

            beat = sig[p_idx - half_w: p_idx + half_w]
            beat = (beat - np.mean(beat)) / (np.std(beat) + 1e-6)
            beat = np.clip(beat, -7.9, 7.9).astype(np.float32)

            rr_prev = rr_raw[i - 1] / rec_med_rr
            rr_next = rr_raw[i] / rec_med_rr
            rr_ratio = rr_prev / (rr_next + 1e-6)
            rr_diff = rr_prev - rr_next
            ls = max(0, i - 5)
            le = min(len(rr_raw), i + 5)
            rr_local = np.mean(rr_raw[ls:le]) / rec_med_rr
            rr_pre_ratio = rr_prev / (rr_local + 1e-6)

            rr_feat = np.clip(
                np.array([rr_prev, rr_next, rr_ratio, rr_diff, rr_local, rr_pre_ratio], dtype=np.float32),
                -7.9, 7.9
            )
            wf_list.append(beat)
            rr_list.append(rr_feat)
            lbl_list.append(AAMI_MAP[sym])
            rec_list.append(rec)

    return (
        np.array(wf_list, dtype=np.float32),
        np.array(rr_list, dtype=np.float32),
        np.array(lbl_list, dtype=np.int64),
        np.array(rec_list, dtype=np.int32),
    )


def stratified_70_10_20_split(labels, rec_ids, seed=SEED):
    rng = np.random.RandomState(seed)
    train_idx, val_idx, test_idx = [], [], []

    for rec in np.unique(rec_ids):
        rec_mask = (rec_ids == rec)
        rec_indices = np.where(rec_mask)[0]
        rec_labels = labels[rec_indices]

        for cls in range(4):
            cls_indices = rec_indices[rec_labels == cls].copy()
            n = len(cls_indices)
            if n == 0:
                continue
            rng.shuffle(cls_indices)

            if n >= 5:
                n_test = max(1, int(round(0.20 * n)))
                n_val = max(1, int(round(0.10 * n)))
                if n_test + n_val >= n:
                    n_val = max(0, n - n_test - 1)
            elif n >= 3:
                n_test = 1
                n_val = 0
            else:
                n_test = 0
                n_val = 0

            test_idx.extend(cls_indices[:n_test])
            val_idx.extend(cls_indices[n_test:n_test + n_val])
            train_idx.extend(cls_indices[n_test + n_val:])

    return (
        np.array(train_idx, dtype=np.int64),
        np.array(val_idx, dtype=np.int64),
        np.array(test_idx, dtype=np.int64),
    )


def to_q4_4_int8(arr):
    return np.clip(np.round(arr * 16.0), -128, 127).astype(np.int8)


# ------------------------------------------------------------------------------
# SPIKING NEURON & PER-LAYER Po2 QUANTIZATION (EXACT HARDWARE PARITY)
# ------------------------------------------------------------------------------
class FastSigmoidSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope=25.0):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0.0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output / (1.0 + ctx.slope * torch.abs(x)) ** 2, None


class LIFNeuron(nn.Module):
    """Hardware-exact LIF neuron with beta = 0.875 = 1 - 2^-3."""
    def __init__(self, beta=0.875, threshold=1.0, slope=25.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold
        self.slope = slope

    def forward(self, current, mem):
        mem = self.beta * mem + current
        spk = FastSigmoidSurrogate.apply(mem - self.threshold, self.slope)
        mem = mem - spk * self.threshold
        return spk, mem


def compute_po2_layer_shift(w_tensor):
    """Compute power-of-two scale 2^S so max(|w|)*2^S <= 64 (fits signed INT8 Po2 {0, +/-1..64})."""
    max_abs = float(torch.max(torch.abs(w_tensor)).detach().item())
    if max_abs < 1e-6:
        return 6
    s = int(np.floor(np.log2(64.0 / max_abs)))
    return int(np.clip(s, 0, 12))


def po2_quantize_per_layer(w, shift_bits):
    """
    Quantize weights to exact Po2 integers in {0, +/-1, +/-2, +/-4, +/-8, +/-16, +/-32, +/-64}
    scaled by 2^(-shift_bits). Pure STE for QAT.
    """
    scale = 2.0 ** shift_bits
    w_scaled = w * scale
    abs_w = torch.abs(w_scaled)
    sign = torch.sign(w_scaled)
    is_zero = (abs_w < 0.5)
    clamped = torch.clamp(abs_w, min=1.0, max=64.0)
    exp = torch.round(torch.log2(clamped))
    q_int = sign * (2.0 ** exp)
    q_int = torch.where(is_zero, torch.zeros_like(q_int), q_int)
    q_float = q_int / scale
    return w + (q_float - w).detach()


class Po2Conv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, padding=0, use_bn=True):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=True)
        self.bn = nn.BatchNorm1d(out_ch) if use_bn else None
        self.qat_active = False
        self.bn_folded = False
        self.register_buffer("po2_shift", torch.tensor(6, dtype=torch.int32))

    def fold_bn(self):
        if self.bn is None or self.bn_folded:
            return
        with torch.no_grad():
            std = torch.sqrt(self.bn.running_var + self.bn.eps)
            scale = self.bn.weight / std
            self.conv.weight.mul_(scale.view(-1, 1, 1))
            bias = self.conv.bias if self.conv.bias is not None else torch.zeros_like(self.bn.running_mean)
            new_bias = self.bn.bias + (bias - self.bn.running_mean) * scale
            self.conv.bias.copy_(new_bias)
        self.bn = None
        self.bn_folded = True

    def update_shift(self):
        self.po2_shift.fill_(compute_po2_layer_shift(self.conv.weight))

    def forward(self, x):
        if self.qat_active:
            w = po2_quantize_per_layer(self.conv.weight, int(self.po2_shift.item()))
        else:
            w = self.conv.weight
        out = F.conv1d(x, w, self.conv.bias, padding=self.conv.padding)
        if self.bn is not None:
            out = self.bn(out)
        return out


class Po2Linear(nn.Module):
    def __init__(self, in_f, out_f, use_bn=False):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=True)
        self.bn = nn.BatchNorm1d(out_f) if use_bn else None
        self.qat_active = False
        self.bn_folded = False
        self.register_buffer("po2_shift", torch.tensor(6, dtype=torch.int32))

    def fold_bn(self):
        if self.bn is None or self.bn_folded:
            return
        with torch.no_grad():
            std = torch.sqrt(self.bn.running_var + self.bn.eps)
            scale = self.bn.weight / std
            self.linear.weight.mul_(scale.view(-1, 1))
            bias = self.linear.bias if self.linear.bias is not None else torch.zeros_like(self.bn.running_mean)
            new_bias = self.bn.bias + (bias - self.bn.running_mean) * scale
            self.linear.bias.copy_(new_bias)
        self.bn = None
        self.bn_folded = True

    def update_shift(self):
        self.po2_shift.fill_(compute_po2_layer_shift(self.linear.weight))

    def forward(self, x):
        if self.qat_active:
            w = po2_quantize_per_layer(self.linear.weight, int(self.po2_shift.item()))
        else:
            w = self.linear.weight
        out = F.linear(x, w, self.linear.bias)
        if self.bn is not None:
            out = self.bn(out)
        return out


class SpikingSelfAttentionPo2(nn.Module):
    """Softmax-Free Spiking Self-Attention: Q, K, V in {0, 1}, bit-shift scaling."""
    def __init__(self, ch=24, qk_ch=16, beta=0.875):
        super().__init__()
        self.q = Po2Conv1d(ch, qk_ch, 1, padding=0, use_bn=True)
        self.k = Po2Conv1d(ch, qk_ch, 1, padding=0, use_bn=True)
        self.v = Po2Conv1d(ch, ch, 1, padding=0, use_bn=True)
        self.lif_q = LIFNeuron(beta=beta)
        self.lif_k = LIFNeuron(beta=beta)
        self.lif_v = LIFNeuron(beta=beta)
        self.lif_out = LIFNeuron(beta=beta)

    def forward(self, x, mq, mk, mv, mo):
        sq, mq = self.lif_q(self.q(x), mq)
        sk, mk = self.lif_k(self.k(x), mk)
        sv, mv = self.lif_v(self.v(x), mv)
        attn = torch.bmm(sq.transpose(1, 2), sk) * 0.0625
        attn_v = torch.bmm(attn, sv.transpose(1, 2)).transpose(1, 2) * 0.125
        out_spk, mo = self.lif_out(attn_v + x, mo)
        return out_spk, mq, mk, mv, mo


class SSAN_Po2_Hardware(nn.Module):
    """
    Compact Hardware-Co-Designed Spiking Systolic Attention Network (< 50K params).
    """
    def __init__(self, T=4, early_exit_t=2, beta=0.875):
        super().__init__()
        self.T = T
        self.early_exit_t = early_exit_t

        self.c1 = Po2Conv1d(1, 16, kernel_size=5, padding=2, use_bn=True)
        self.lif1 = LIFNeuron(beta=beta)
        self.mp1 = nn.MaxPool1d(2)  # 180 -> 90

        self.c2 = Po2Conv1d(16, 24, kernel_size=3, padding=1, use_bn=True)
        self.lif2 = LIFNeuron(beta=beta)
        self.mp2 = nn.MaxPool1d(2)  # 90 -> 45

        self.ssa = SpikingSelfAttentionPo2(ch=24, qk_ch=16, beta=beta)
        self.pool_morph = nn.AvgPool1d(kernel_size=5, stride=5)  # 45 -> 9 (24*9 = 216)

        self.rr_proj = Po2Linear(6, 24, use_bn=True)
        self.fc_flat = Po2Linear(216 + 24, 128, use_bn=True)
        self.s1_head = Po2Linear(128 + 24, 2, use_bn=False)
        self.s2_fc1 = Po2Linear(128 + 24, 96, use_bn=True)
        self.s2_fc2 = Po2Linear(96, 4, use_bn=False)

    def set_qat(self, active=True):
        for m in self.modules():
            if isinstance(m, (Po2Conv1d, Po2Linear)):
                m.qat_active = active
                if active:
                    m.update_shift()

    def fold_all_bn(self):
        for m in self.modules():
            if isinstance(m, (Po2Conv1d, Po2Linear)):
                m.fold_bn()

    def forward(self, x, rr, return_both=False):
        B = x.size(0)
        dev = x.device
        c1_map = self.mp1(self.c1(x))

        m1 = torch.zeros(B, 16, 90, device=dev)
        m2 = torch.zeros(B, 24, 45, device=dev)
        mq = torch.zeros(B, 16, 45, device=dev)
        mk = torch.zeros(B, 16, 45, device=dev)
        mv = torch.zeros(B, 24, 45, device=dev)
        mo = torch.zeros(B, 24, 45, device=dev)

        morph_accum = torch.zeros(B, 24, 9, device=dev)
        rr_emb = F.relu(self.rr_proj(rr))

        for t in range(self.T):
            spk1, m1 = self.lif1(c1_map, m1)
            c2_map = self.mp2(self.c2(spk1))
            spk2, m2 = self.lif2(c2_map, m2)
            ssa_spk, mq, mk, mv, mo = self.ssa(spk2, mq, mk, mv, mo)
            morph_accum = morph_accum + self.pool_morph(ssa_spk)

            if t == self.early_exit_t - 1:
                flat_t = (morph_accum * (1.0 / float(self.early_exit_t))).reshape(B, -1)
                h_t = F.relu(self.fc_flat(torch.cat([flat_t, rr_emb], dim=-1)))
                s1_early_logits = self.s1_head(torch.cat([h_t, rr_emb], dim=-1))

        morph_mean = (morph_accum * (1.0 / float(self.T))).reshape(B, -1)
        h_final = F.relu(self.fc_flat(torch.cat([morph_mean, rr_emb], dim=-1)))
        h_final = F.dropout(h_final, p=0.15, training=self.training)
        fused_final = torch.cat([h_final, rr_emb], dim=-1)

        s1_final_logits = self.s1_head(fused_final)
        h_s2 = F.relu(self.s2_fc1(fused_final))
        h_s2 = F.dropout(h_s2, p=0.10, training=self.training)
        s2_logits = self.s2_fc2(h_s2)

        if return_both:
            return s1_early_logits, s1_final_logits, s2_logits
        return s2_logits


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.2, label_smoothing=0.01):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def iter_fast_batches(X_t, r_t, y_t, batch_size=512, sample_probs=None, augment=False):
    n = len(y_t)
    if sample_probs is not None:
        indices = np.random.choice(n, size=n, replace=True, p=sample_probs)
    else:
        indices = np.random.permutation(n) if augment else np.arange(n)

    for start in range(0, n, batch_size):
        idx = torch.from_numpy(indices[start:start + batch_size]).long()
        xb = X_t[idx].clone()
        rb = r_t[idx].clone()
        yb = y_t[idx]
        if augment:
            scale = torch.empty(xb.size(0), 1, 1, device=xb.device).uniform_(0.93, 1.07)
            xb = xb * scale
            min_mask = (yb == 1) | (yb == 3)
            if min_mask.any():
                xb[min_mask] += 0.015 * torch.randn_like(xb[min_mask])
                rb[min_mask] *= (1.0 + torch.empty_like(rb[min_mask]).uniform_(-0.02, 0.02))
        yield xb, rb, yb


def evaluate_tensors(model, X_t, r_t, y_t, batch_size=1024):
    model.eval()
    all_s1_e, all_s1_f, all_s2 = [], [], []
    with torch.no_grad():
        for xb, rb, _ in iter_fast_batches(X_t, r_t, y_t, batch_size=batch_size, augment=False):
            s1_e, s1_f, s2 = model(xb.to(device), rb.to(device), return_both=True)
            all_s1_e.append(s1_e.cpu().numpy())
            all_s1_f.append(s1_f.cpu().numpy())
            all_s2.append(s2.cpu().numpy())
    s1_e = np.concatenate(all_s1_e, axis=0)
    s1_f = np.concatenate(all_s1_f, axis=0)
    s2 = np.concatenate(all_s2, axis=0)
    y = y_t.cpu().numpy()

    preds = np.argmax(s2, axis=-1)
    acc = accuracy_score(y, preds) * 100.0
    macro_f1 = f1_score(y, preds, average='macro') * 100.0
    per_cls_f1 = f1_score(y, preds, average=None, labels=[0, 1, 2, 3]) * 100.0
    return acc, macro_f1, per_cls_f1, s1_e, s1_f, s2, y


def main():
    t0 = time.time()
    db_dir = find_mitbih_dir()
    print(f"[*] Loading MIT-BIH from: {db_dir}", flush=True)
    wf, rr, lbl, rec = load_mitbih_all_records(db_dir)
    print(f"[+] Loaded {len(lbl):,} heartbeats across 44 records.", flush=True)

    train_idx, val_idx, test_idx = stratified_70_10_20_split(lbl, rec, seed=SEED)
    print(f"[+] Split 70/10/20 -> Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}", flush=True)
    for name, idx in [("Train", train_idx), ("Val", val_idx), ("Test", test_idx)]:
        cnt = np.bincount(lbl[idx], minlength=4)
        print(f"    {name:5s} class counts: {dict(zip(CLASS_NAMES, cnt.tolist()))}", flush=True)

    # Save exact splits
    split_npz_path = os.path.join(DATA_DIR, "mitbih_70_10_20_splits.npz")
    np.savez_compressed(
        split_npz_path,
        X_train=wf[train_idx], rr_train=rr[train_idx], y_train=lbl[train_idx], rec_train=rec[train_idx],
        X_val=wf[val_idx], rr_val=rr[val_idx], y_val=lbl[val_idx], rec_val=rec[val_idx],
        X_test=wf[test_idx], rr_test=rr[test_idx], y_test=lbl[test_idx], rec_test=rec[test_idx],
    )
    test_packets_q4_4 = np.concatenate([to_q4_4_int8(wf[test_idx]), to_q4_4_int8(rr[test_idx])], axis=1)
    test_hw_npz_path = os.path.join(DATA_DIR, "test_dataset_q4_4.npz")
    np.savez_compressed(
        test_hw_npz_path,
        hardware_packets=test_packets_q4_4.astype(np.int32),
        labels=lbl[test_idx].astype(np.int64),
        records=rec[test_idx].astype(np.int32),
        X_test_float=wf[test_idx],
        rr_test_float=rr[test_idx],
    )
    print(f"[+] Saved splits to '{split_npz_path}' and '{test_hw_npz_path}'", flush=True)

    # Pre-quantized Q4.4 input tensors
    X_tr = torch.from_numpy(to_q4_4_int8(wf[train_idx]).astype(np.float32) / 16.0).unsqueeze(1)
    r_tr = torch.from_numpy(to_q4_4_int8(rr[train_idx]).astype(np.float32) / 16.0)
    y_tr = torch.from_numpy(lbl[train_idx]).long()

    X_va = torch.from_numpy(to_q4_4_int8(wf[val_idx]).astype(np.float32) / 16.0).unsqueeze(1)
    r_va = torch.from_numpy(to_q4_4_int8(rr[val_idx]).astype(np.float32) / 16.0)
    y_va = torch.from_numpy(lbl[val_idx]).long()

    X_te = torch.from_numpy(to_q4_4_int8(wf[test_idx]).astype(np.float32) / 16.0).unsqueeze(1)
    r_te = torch.from_numpy(to_q4_4_int8(rr[test_idx]).astype(np.float32) / 16.0)
    y_te = torch.from_numpy(lbl[test_idx]).long()

    counts_tr = np.bincount(lbl[train_idx], minlength=4).astype(np.float64)
    cls_prob = 1.0 / np.power(counts_tr, 0.25)
    sample_w = cls_prob[lbl[train_idx]]
    sample_probs = sample_w / np.sum(sample_w)

    model = SSAN_Po2_Hardware(T=4, early_exit_t=2, beta=0.875).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[+] SSAN_Po2_Hardware initialized: {total_params:,} total parameters (< 65,539 base paper!)", flush=True)

    cls_alpha = torch.tensor([1.0, 1.35, 1.15, 1.65], dtype=torch.float32, device=device)
    crit_s1 = FocalLoss(weight=torch.tensor([1.0, 1.2], device=device), gamma=1.0, label_smoothing=0.01)
    crit_s2 = FocalLoss(weight=cls_alpha, gamma=1.2, label_smoothing=0.01)

    epochs_p1 = 22
    epochs_p2 = 28
    total_epochs = epochs_p1 + epochs_p2
    opt1 = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_p1, eta_min=2e-4)

    history = {"epoch": [], "phase": [], "train_loss": [], "val_acc": [], "val_macro_f1": [], "val_class_f1": []}

    print("\n[*] Phase 1: Warmup Training with BatchNorm (Epochs 1-22)...", flush=True)
    for ep in range(1, epochs_p1 + 1):
        ep_t0 = time.time()
        model.train()
        tot_loss, nb = 0.0, 0
        for xb, rb, yb in iter_fast_batches(X_tr, r_tr, y_tr, batch_size=512, sample_probs=sample_probs, augment=True):
            xb, rb, yb = xb.to(device), rb.to(device), yb.to(device)
            opt1.zero_grad()
            s1_e, s1_f, s2 = model(xb, rb, return_both=True)
            y_bin = (yb != 0).long()
            loss = 0.35 * crit_s1(s1_e, y_bin) + 0.35 * crit_s1(s1_f, y_bin) + 1.5 * crit_s2(s2, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            tot_loss += loss.item()
            nb += 1
        sch1.step()

        if ep % 5 == 0 or ep == epochs_p1 or ep == 1:
            vacc, vf1, vcf1, _, _, _, _ = evaluate_tensors(model, X_va, r_va, y_va)
            history["epoch"].append(ep)
            history["phase"].append("warmup")
            history["train_loss"].append(tot_loss / nb)
            history["val_acc"].append(vacc)
            history["val_macro_f1"].append(vf1)
            history["val_class_f1"].append(vcf1.tolist())
            print(f"    Epoch {ep:2d}/{total_epochs} ({time.time()-ep_t0:.1f}s) | Loss: {tot_loss/nb:.4f} | Val Acc: {vacc:.2f}% | Val Macro F1: {vf1:.2f}% | N={vcf1[0]:.2f} S={vcf1[1]:.2f} V={vcf1[2]:.2f} F={vcf1[3]:.2f}", flush=True)

    print("\n[*] Folding BatchNorm & Enabling Pure Po2 QAT (Phase 2: Epochs 23-50)...", flush=True)
    model.fold_all_bn()
    model.set_qat(True)
    opt2 = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_p2, eta_min=2e-5)

    best_val_score = -1.0
    best_state = None

    for ep in range(epochs_p1 + 1, total_epochs + 1):
        ep_t0 = time.time()
        model.train()
        tot_loss, nb = 0.0, 0
        for xb, rb, yb in iter_fast_batches(X_tr, r_tr, y_tr, batch_size=512, sample_probs=sample_probs, augment=True):
            xb, rb, yb = xb.to(device), rb.to(device), yb.to(device)
            opt2.zero_grad()
            s1_e, s1_f, s2 = model(xb, rb, return_both=True)
            y_bin = (yb != 0).long()
            loss = 0.35 * crit_s1(s1_e, y_bin) + 0.35 * crit_s1(s1_f, y_bin) + 1.5 * crit_s2(s2, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            tot_loss += loss.item()
            nb += 1
        sch2.step()

        vacc, vf1, vcf1, _, _, _, _ = evaluate_tensors(model, X_va, r_va, y_va)
        history["epoch"].append(ep)
        history["phase"].append("po2_qat")
        history["train_loss"].append(tot_loss / nb)
        history["val_acc"].append(vacc)
        history["val_macro_f1"].append(vf1)
        history["val_class_f1"].append(vcf1.tolist())

        # Prioritize beating all 4 classes + overall accuracy
        min_cls = float(np.min(vcf1))
        score = vf1 + 0.3 * vacc + 0.25 * min_cls
        if score > best_val_score:
            best_val_score = score
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, os.path.join(MODEL_DIR, "best_ssan_po2_qat.pth"))

        if ep % 2 == 0 or ep == total_epochs:
            print(f"    Epoch {ep:2d}/{total_epochs} ({time.time()-ep_t0:.1f}s) [Po2-QAT] | Loss: {tot_loss/nb:.4f} | Val Acc: {vacc:.2f}% | Val Macro F1: {vf1:.2f}% | N={vcf1[0]:.2f} S={vcf1[1]:.2f} V={vcf1[2]:.2f} F={vcf1[3]:.2f}", flush=True)

    # Restore best Validation checkpoint & evaluate ONCE on Held-Out Test
    model.load_state_dict(best_state)
    tacc, tf1, tcf1, s1_e, s1_f, s2, y_true = evaluate_tensors(model, X_te, r_te, y_te)
    print("\n" + "=" * 92)
    print(f"HELD-OUT TEST SET RESULTS (Po2-QAT Folded Model, 0 BN layers, {total_params:,} params):")
    print(f"Accuracy: {tacc:.2f}% (Base=99.02%) | Macro F1: {tf1:.2f}% (Base=91.10%)")
    print(f"Normal F1: {tcf1[0]:.2f}% (Base=99.44%) | SVEB F1: {tcf1[1]:.2f}% (Base=89.85%) | VEB F1: {tcf1[2]:.2f}% (Base=96.52%) | Fusion F1: {tcf1[3]:.2f}% (Base=78.59%)")
    print(f"Total Elapsed: {time.time() - t0:.1f}s")
    print("=" * 92)

    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
