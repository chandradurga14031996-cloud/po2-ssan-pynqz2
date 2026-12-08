import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PAPER_DIR, "figures")
RES_FIG_DIR = os.path.join(os.path.dirname(PAPER_DIR), "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#eef4fb", ec="#1f4e78",
             lw=1.4, title_fs=9.6, sub_fs=8.0, bold_title=True, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    if subtitle:
        title_y = y + h * 0.72 if "\n" in title else y + h * 0.69
        sub_y = y + h * 0.27 if "\n" in title else y + h * 0.30
        ax.text(cx, title_y, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold_title else "normal",
                color="#111111", linespacing=1.15, zorder=zorder + 1)
        ax.text(cx, sub_y, subtitle, ha="center", va="center",
                fontsize=sub_fs, color="#2b2b2b", linespacing=1.22, zorder=zorder + 1)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold_title else "normal",
                color="#111111", linespacing=1.15, zorder=zorder + 1)


def arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, color="#2b2b2b",
          lw=1.45, ls="-", rad=0.0, fs=8.3):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.42",
                        color=color, lw=lw, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=4
    )
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=5)


def make_diag1_architecture():
    """Full-width End-to-End Po2-SSAN & Dynamic Temporal Cascade (DTC) diagram."""
    fig, ax = plt.subplots(figsize=(15.5, 6.4), dpi=300)
    ax.set_xlim(0, 31.0)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    ax.text(15.5, 12.15, "Proposed Zero-DSP Power-of-Two Spiking Self-Attention Network (Po2-SSAN) with Dynamic Temporal Cascade",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0f172a")

    # Background group box for Spiking Temporal Loop
    loop_bg = FancyBboxPatch(
        (6.45, 4.05), 13.4, 7.35,
        boxstyle="round,pad=0.05,rounding_size=0.22",
        facecolor="#f7fafc", edgecolor="#3a6ea5", linewidth=1.35, linestyle="--", zorder=1
    )
    ax.add_patch(loop_bg)
    ax.text(13.15, 11.05, "Spiking Temporal & Self-Attention Loop (t = 1 ... T, T_max = 4)",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color="#1b4965", zorder=2)

    # Row 1: ECG Input -> Conv1 -> LIF1 -> Conv2 -> LIF2 -> SSA
    draw_box(ax, 0.35, 8.20, 2.55, 2.05, "ECG Beat Input", "180 samples (Q4.4)\nINT8 [-128, 127]", fc="#fff4e5", ec="#b45309")
    draw_box(ax, 3.40, 8.20, 2.65, 2.05, "Po2 Conv1 + MP2", "1->16 ch, k=5\n90x16, SH_C1 = 0", fc="#e8f1fa", ec="#1f4e78")
    draw_box(ax, 6.75, 8.20, 2.35, 2.05, "LIF1 Layer", "beta = 1 - 2^-3\n16x90 binary spk1", fc="#e6f7ed", ec="#1b7f46")
    draw_box(ax, 9.60, 8.20, 2.75, 2.05, "Po2 Conv2 + MP2", "16->24 ch, k=3\nZero-mult spike acc", fc="#e8f1fa", ec="#1f4e78")
    draw_box(ax, 12.85, 8.20, 2.35, 2.05, "LIF2 Layer", "beta = 0.875\n24x45 binary spk2", fc="#e6f7ed", ec="#1b7f46")

    # SSA block
    draw_box(ax, 15.80, 6.80, 3.70, 3.55, "Softmax-Free SSA",
             "Q, K: 24->16; V: 24->24\nPopcount(sq & sk) >> 4\nAttn*sv >> 3 + spk2\nLIF_out -> AvgPool5",
             fc="#f3ecfa", ec="#5b2c82", title_fs=9.8, sub_fs=8.0)

    # Temporal accumulation
    draw_box(ax, 15.80, 4.35, 3.70, 1.85, "Temporal Accum + Avg",
             "morph_accum: 24x9 = 216\nScale 1638>>6 (t=2), >>7 (t=4)",
             fc="#eef7fb", ec="#1b4965", title_fs=9.1, sub_fs=7.6)

    # Bottom RR branch
    draw_box(ax, 0.35, 1.25, 2.95, 2.05, "RR-Interval\nFeatures", "6 normalized ratios\nQ4.4 INT8 [-128, 127]", fc="#fff4e5", ec="#b45309", title_fs=9.3, sub_fs=7.8)
    draw_box(ax, 3.90, 1.25, 3.15, 2.05, "Po2 RR Projection", "Linear 6->24 + ReLU\nSH_RR=-1, rr_emb[0..23]", fc="#e8f1fa", ec="#1f4e78", title_fs=9.3, sub_fs=7.8)

    # Fusion & Shared FC + Heads (with wide spacing between columns!)
    draw_box(ax, 20.55, 5.75, 2.95, 2.30, "Fusion Concat\n& Shared FC", "[216 morph + 24 rr_emb]\n240->128 Po2 + ReLU\nSH_FC=5 -> hq8[0..127]", fc="#e8f1fa", ec="#1f4e78", title_fs=9.3, sub_fs=7.8)
    draw_box(ax, 20.55, 1.95, 2.95, 2.25, "Stage-1 Binary\nHead", "[128 hq8 + 24 rr_emb]\n152->2 Po2 (SH_S1=7)\nLogits z0 (N), z1 (Abn)", fc="#fff1f2", ec="#9f1239", title_fs=9.3, sub_fs=7.8)

    draw_box(ax, 24.15, 1.95, 3.05, 2.25, "DTC Gate\n(at t = 2)", "z0 - z1 >= DTC_MARGIN\n(256 in Q8.8 = 1.0)\n87.74% Early Exit", fc="#fef9c3", ec="#a16207", title_fs=9.3, sub_fs=7.8)
    draw_box(ax, 27.75, 1.95, 2.90, 2.25, "Early-Exit\nOutput", "Class = Normal (N)\nt_used = 2 | 135,300 cyc\n1.353 ms @ 100 MHz", fc="#dcfce7", ec="#166534", title_fs=9.3, sub_fs=7.8)

    draw_box(ax, 24.15, 5.75, 3.05, 2.30, "Stage-2 Classifier\n(t = 4)", "Run t=3,4 on uncertain\n152->96 ReLU (SH=6)\n96->4 Logits (SH=7)", fc="#e8f1fa", ec="#1f4e78", title_fs=9.3, sub_fs=7.8)
    draw_box(ax, 27.75, 5.75, 2.90, 2.30, "Final 4-Class\nOutput", "2-Stage Argmax Tree\n{N, SVEB, VEB, Fusion}\n255,622 cyc (2.556 ms)", fc="#dcfce7", ec="#166534", title_fs=9.3, sub_fs=7.8)

    # Arrows
    arrow(ax, 2.90, 9.22, 3.40, 9.22)
    arrow(ax, 6.05, 9.22, 6.75, 9.22)
    arrow(ax, 9.10, 9.22, 9.60, 9.22)
    arrow(ax, 12.35, 9.22, 12.85, 9.22)
    arrow(ax, 15.20, 9.22, 15.80, 9.22)
    arrow(ax, 17.65, 6.80, 17.65, 6.20)

    # Loop back from Temporal Accum to LIF1 (t < T)
    arrow(ax, 15.80, 5.25, 7.92, 8.20, label="Next timestep t (if t=1 or DTC uncertain)",
          lx=11.35, ly=5.55, color="#1b4965", ls="--", rad=-0.22)

    # Temporal accum -> Fusion
    arrow(ax, 19.50, 5.30, 20.55, 6.60)

    # RR branch -> Concat FC & S1 Head
    arrow(ax, 3.30, 2.27, 3.90, 2.27)
    ax.plot([7.05, 20.05, 20.05], [2.27, 2.27, 7.15], color="#b45309", lw=1.45, zorder=2)
    arrow(ax, 20.05, 7.15, 20.55, 7.15, color="#b45309")
    arrow(ax, 20.05, 3.10, 20.55, 3.10, color="#b45309")
    ax.text(13.5, 2.62, "rr_emb (24-dim Q8.8)", ha="center", va="center", fontsize=8.6,
            fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"))

    arrow(ax, 22.02, 5.75, 22.02, 4.20)
    arrow(ax, 23.50, 3.07, 24.15, 3.07)
    arrow(ax, 27.20, 3.07, 27.75, 3.07, label="YES", lx=27.47, ly=3.45, color="#166534")
    arrow(ax, 25.67, 4.20, 25.67, 5.75, label="NO (12.26%\nt=3,4)", lx=26.65, ly=4.97, color="#9f1239")
    arrow(ax, 23.50, 6.90, 24.15, 6.90, label="t=4", lx=23.82, ly=7.25)
    arrow(ax, 27.20, 6.90, 27.75, 6.90)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "diag1_po2_ssan_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close()


def draw_header_box(ax, x, y, w, h, title, body_lines, header_fc="#1f4e78", body_fc="#f8fbff",
                    ec="#1f4e78", title_color="#ffffff", body_color="#1e293b",
                    lw=1.4, hdr_h=0.72, title_fs=8.5, body_fs=7.1, zorder=3):
    """Draw a sharp IEEE-style block with a colored title header bar and cleanly centered body text."""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=body_fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(card)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=zorder + 0.5
    )
    ax.add_patch(hdr)
    # Square off the bottom corners of the header inside the card using a subtle cover strip
    ax.plot([x + 0.04, x + w - 0.04], [y + h - hdr_h, y + h - hdr_h], color=ec, lw=0.9, zorder=zorder + 1)
    ax.text(x + w / 2.0, y + h - hdr_h / 2.0, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.1, zorder=zorder + 2)
    body_text = "\n".join(body_lines)
    ax.text(x + w / 2.0, y + (h - hdr_h) / 2.0, body_text, ha="center", va="center",
            fontsize=body_fs, color=body_color, linespacing=1.35, zorder=zorder + 2)


def make_diag2_rtl_microarch():
    """RTL Microarchitecture: Non-crossing bus topology, 4-stage Po2 Barrel-Shifter MAC, Popcount SSA, FSM."""
    fig, ax = plt.subplots(figsize=(15.5, 6.7), dpi=300)
    ax.set_xlim(0, 31.2)
    ax.set_ylim(0, 12.8)
    ax.axis("off")

    ax.text(15.6, 12.35, "Zero-DSP Timing-Closed Verilog RTL Microarchitecture (100.0 MHz, 18-State FSM, WNS = +0.244 ns OOC)",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0f172a")

    # Left Column: Input Slave, State BRAM Bank, Po2 ROMs
    draw_header_box(
        ax, 0.35, 9.15, 4.75, 2.35,
        "AXI4-Stream Slave",
        ["s_axis_tdata[7:0], tvalid, tready",
         "180 wave + 6 RR Q4.4 words/beat",
         "FSM: S_READ_IN -> S_CLEAR_MEM"],
        header_fc="#b45309", body_fc="#fffaf0", ec="#b45309", hdr_h=0.62, title_fs=9.4, body_fs=7.8
    )

    draw_header_box(
        ax, 0.35, 5.10, 4.75, 3.30,
        "On-Chip State & Feature BRAMs",
        ["wave_ram (180x8b), c1m (1440x24b)",
         "m1 (1440x24b), m2/mv/mo (1080x24b)",
         "mq, mk (720x24b), morph (216x5b)",
         "hq8 (128x24b), hs2 (96x24b)"],
        header_fc="#1f4e78", body_fc="#f2f7fd", ec="#1f4e78", hdr_h=0.68, title_fs=9.2, body_fs=7.65
    )

    draw_header_box(
        ax, 0.35, 1.00, 4.75, 3.35,
        "Po2 Weight & Bias ROMs\n($readmemh)",
        ["fc_flat_w (30,720x8b) [BRAM ROM]",
         "s2_fc1_w (14,592x8b) [BRAM ROM]",
         "c1 / c2 / q / k / v / rr / s1 / s2_2",
         "48,720 bytes | 350 biases | 0 DSP"],
        header_fc="#5b2c82", body_fc="#f9f5ff", ec="#5b2c82", hdr_h=0.82, title_fs=8.8, body_fs=7.65
    )

    # Non-crossing Synchronous Read/Write Memory Bus Spine (x = 5.65 .. 6.25)
    bus = FancyBboxPatch(
        (5.65, 1.40), 0.62, 9.55,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#e2e8f0", edgecolor="#475569", linewidth=1.25, zorder=2
    )
    ax.add_patch(bus)
    ax.text(5.96, 6.18, "Sync BRAM & Po2 ROM Read/Write Bus", rotation=90,
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e293b", zorder=3)

    # Center-Top: 4-Stage Pipelined Zero-DSP MAC
    pipe_bg = FancyBboxPatch(
        (6.85, 6.40), 15.65, 5.10,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#f4fbf8", edgecolor="#0f766e", lw=1.45, ls="--", zorder=1
    )
    ax.add_patch(pipe_bg)
    ax.text(14.68, 11.08, "4-Stage Pipelined Zero-DSP Barrel-Shifter MAC (1 MAC/cycle Steady State)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0f766e", zorder=2)

    draw_header_box(
        ax, 7.15, 6.80, 3.45, 3.70,
        "Stages 0-1:\nBRAM Fetch",
        ["Issue addr <= base + ic",
         "1-cyc sync read wait",
         "Select BRAM / rr_emb"],
        header_fc="#0f766e", body_fc="#ffffff", ec="#0f766e", hdr_h=0.82, title_fs=9.0, body_fs=7.7
    )
    draw_header_box(
        ax, 11.00, 6.80, 3.45, 3.70,
        "Stage 2:\nRegister Capture",
        ["in_reg[31:0] <= act",
         "w_reg[7:0]  <= w_dout",
         "Decode abs(w) sh[2:0]"],
        header_fc="#0f766e", body_fc="#ffffff", ec="#0f766e", hdr_h=0.82, title_fs=9.0, body_fs=7.7
    )
    draw_header_box(
        ax, 14.85, 6.80, 3.55, 3.70,
        "Stage 3:\nBarrel Shift",
        ["po2_mult(in_reg, w):",
         "Zero -> abs(a) << sh",
         "XOR sign -> prod_reg"],
        header_fc="#b45309", body_fc="#fffdf2", ec="#b45309", hdr_h=0.82, title_fs=9.0, body_fs=7.7
    )
    draw_header_box(
        ax, 18.80, 6.80, 3.40, 3.70,
        "Stage 4:\nAccum & Shift",
        ["acc += prod_reg",
         "apply_shift(acc, SH_l)",
         "+ bias[oc] -> ReLU/RAM"],
        header_fc="#0f766e", body_fc="#ffffff", ec="#0f766e", hdr_h=0.82, title_fs=9.0, body_fs=7.7
    )

    # Center-Bottom: LIF & Popcount SSA Cores
    draw_header_box(
        ax, 6.85, 1.00, 7.45, 4.70,
        "Hardware LIF & Spike-Gated Conv Core",
        ["Leaky Decay (0 DSP): mem - (mem >>> 3) + input",
         "(exact dyadic beta = 0.875 = 1 - 2^-3)",
         "Threshold >= 256 (Q8.8=1.0) -> soft reset (mem - 256)",
         "S_C2_CONV scans binary spk1[0..1439] in LUTRAM:",
         "adds w_ext only when spike == 1 (3-stage pipeline)"],
        header_fc="#1b4965", body_fc="#f2f8fc", ec="#1b4965", hdr_h=0.72, title_fs=9.4, body_fs=7.8
    )

    draw_header_box(
        ax, 14.90, 1.00, 7.60, 4.70,
        "Softmax-Free Popcount Spiking Attention",
        ["Q, K, V projections add only when spk2 == 1",
         "attn_pop = popcount(sq[0..15, i] & sk[0..15, j])",
         "2-stage pipelined attn accum across pos_j = 0..44",
         "Morph pool: scale_morph_1638 (shifts 10,9,6,5,2,1)",
         "+ >>6 (t=2 early exit) or >>7 (t=4 final) [0 dividers]"],
        header_fc="#5b2c82", body_fc="#f9f5ff", ec="#5b2c82", hdr_h=0.72, title_fs=9.4, body_fs=7.8
    )

    # Right Column: DTC & Telemetry
    draw_header_box(
        ax, 23.40, 6.40, 7.45, 5.10,
        "Dynamic Temporal Cascade & Pipelined Argmax",
        ["At EARLY_EXIT_T (t = 2): Check",
         "s1_logits[0] - s1_logits[1] >= DTC_MARGIN_Q8 (256)",
         "True  -> Early exit (135,300 cyc | 1.353 ms | 87.74%)",
         "False -> Run t=3,4 -> S_S2_FC1 -> S_S2_FC2",
         "S_ARGMAX: 2-stage pairwise comparator tree",
         "(255,622 cyc full 4-timestep | 2.556 ms)"],
        header_fc="#a16207", body_fc="#fefce8", ec="#a16207", hdr_h=0.72, title_fs=9.4, body_fs=7.8
    )

    draw_header_box(
        ax, 23.40, 1.00, 7.45, 4.70,
        "AXI4-Stream Master & Verification Telemetry",
        ["m_axis_tdata[31:0] packed diagnostic word:",
         "  [1:0]  final_class_id (N=0, S=1, V=2, F=3)",
         "  [5:2]  t_used_out (2 or 4 timesteps)",
         "  [6]    early_exit_triggered (1 or 0)",
         "cycle_counter & probe_* debug registers",
         "Full SoC: 17,270 LUT | 13,825 FF | 34 BRAM | 0 DSP"],
        header_fc="#166534", body_fc="#f0fdf4", ec="#166534", hdr_h=0.72, title_fs=9.4, body_fs=7.8
    )

    # Strictly Orthogonal, Non-Crossing Arrows!
    arrow(ax, 2.72, 9.15, 2.72, 8.40)                 # Slave -> BRAM Bank
    arrow(ax, 5.10, 6.75, 5.65, 6.75, color="#1f4e78") # BRAM Bank -> Bus Spine
    arrow(ax, 5.10, 2.68, 5.65, 2.68, color="#5b2c82") # Po2 ROMs -> Bus Spine

    arrow(ax, 6.27, 8.65, 7.15, 8.65, color="#0f766e") # Bus Spine -> Stages 0-1
    arrow(ax, 6.27, 3.35, 6.85, 3.35, color="#1b4965") # Bus Spine -> LIF & Conv Core

    arrow(ax, 10.60, 8.65, 11.00, 8.65, color="#0f766e") # Stage 0-1 -> 2
    arrow(ax, 14.45, 8.65, 14.85, 8.65, color="#b45309") # Stage 2 -> 3
    arrow(ax, 18.40, 8.65, 18.80, 8.65, color="#0f766e") # Stage 3 -> 4

    arrow(ax, 14.30, 3.35, 14.90, 3.35, color="#5b2c82") # LIF Core -> Popcount SSA

    # Stage 4 -> DTC (upper straight arrow, y=8.95)
    arrow(ax, 22.20, 8.95, 23.40, 8.95, color="#0f766e")

    # Popcount SSA -> DTC (clean orthogonal outer rail, strictly below Stage 4 output!)
    ax.plot([22.50, 22.95, 22.95], [3.35, 3.35, 7.45], color="#5b2c82", lw=1.55, zorder=4)
    arrow(ax, 22.95, 7.45, 23.40, 7.45, color="#5b2c82")

    # DTC -> AXI4-Stream Master
    arrow(ax, 27.12, 6.40, 27.12, 5.70, color="#166534")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "diag2_rtl_microarch.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_diag3_pynqz2_soc():
    """Zynq-7020 PYNQ-Z2 Vivado Block Design diagram matching create_ssan_bd.tcl."""
    fig, ax = plt.subplots(figsize=(15.5, 5.6), dpi=300)
    ax.set_xlim(0, 31.0)
    ax.set_ylim(0, 10.8)
    ax.axis("off")

    ax.text(15.5, 10.35, "PYNQ-Z2 (xc7z020clg400-1) Vivado SoC Block Architecture @ 100.0 MHz  (All Constraints Met, WNS = +0.162 ns)",
            ha="center", va="center", fontsize=11.3, fontweight="bold", color="#0f172a")

    # PS7 Domain
    ps_bg = FancyBboxPatch((0.4, 0.7), 6.8, 8.9, boxstyle="round,pad=0.05,rounding_size=0.2",
                           facecolor="#f1f5f9", edgecolor="#334155", lw=1.4, ls="--", zorder=1)
    ax.add_patch(ps_bg)
    ax.text(3.8, 9.20, "Processing System (PS7)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1e293b")

    draw_box(ax, 0.85, 6.05, 5.9, 2.65, "ARM Cortex-A9 Dual-Core\n(processing_system7_0)",
             "PYNQ Linux + pynq_z2_tester.py\nFCLK_CLK0 = 100 MHz | FCLK_RESET0_N\n512 MB DDR3 (20,114 test beats)",
             fc="#e2e8f0", ec="#334155", title_fs=9.4, sub_fs=7.9)
    draw_box(ax, 0.85, 3.25, 5.9, 2.20, "System Reset Controller\n(rst_ps7_0_100M)",
             "Synchronous peripheral_aresetn\nDistributed across all PL IPs",
             fc="#e2e8f0", ec="#475569", title_fs=9.4, sub_fs=7.9)
    draw_box(ax, 0.85, 1.05, 5.9, 1.70, "PS-PL AXI Interfaces",
             "M_AXI_GP0 (32b) | S_AXI_HP0 (64b)",
             fc="#f8fafc", ec="#64748b", title_fs=9.4, sub_fs=7.9)

    # PL Domain
    pl_bg = FancyBboxPatch((8.0, 0.7), 22.6, 8.9, boxstyle="round,pad=0.05,rounding_size=0.2",
                           facecolor="#f0f9ff", edgecolor="#0369a1", lw=1.4, ls="--", zorder=1)
    ax.add_patch(pl_bg)
    ax.text(19.3, 9.20, "Programmable Logic (PL) — Routed SoC Total: 17,270 LUTs (32.46%) | 13,825 FFs (12.99%) | 34 BRAM Tiles | 0 / 220 DSPs",
            ha="center", va="center", fontsize=10.1, fontweight="bold", color="#0c4a6e")

    draw_box(ax, 8.65, 6.20, 5.2, 2.35, "AXI Interconnect\n(ps7_0_axi_periph)",
             "377 LUTs | 484 FFs\nM00_AXI -> AXI-Lite DMA Control",
             fc="#e0f2fe", ec="#0369a1", title_fs=9.4, sub_fs=8.0)

    draw_box(ax, 8.65, 1.45, 5.2, 2.75, "AXI SmartConnect\n(axi_smc)",
             "2,032 LUTs | 2,796 FFs\nMerges MM2S + S2MM streams\nonto PS7 S_AXI_HP0 (DDR3)",
             fc="#e0f2fe", ec="#0369a1", title_fs=9.4, sub_fs=8.0)

    draw_box(ax, 15.10, 3.00, 6.0, 4.70, "AXI DMA Engine\n(axi_dma_0, Simple SG=0)",
             "1,285 LUTs | 1,677 FFs | 2 RAMB36\n32-bit M_AXIS_MM2S (186 words/beat)\n32-bit S_AXIS_S2MM (1 packed word out)\nPS <-> PL Transfer @ 100.0 MHz",
             fc="#fef9c3", ec="#a16207", title_fs=9.6, sub_fs=8.1)

    draw_box(ax, 22.55, 2.15, 7.45, 5.95, "Po2-SSAN Core\n(ssan_accelerator_top_0)",
             "13,560 LUTs | 8,835 FFs (in SoC)\n13,028 LUTs | 8,864 FFs (Standalone OOC)\n19 RAMB36 + 26 RAMB18 (64 eq. BRAM18)\n0 DSP48E1 Slices (100% DSP-Free)\n63.0 mW 2-Vec SAIF PL Dyn (99.71% nets)\n1.500 ms PL Core | 3.1129 ms Live Board DMA+PL",
             fc="#dcfce7", ec="#166534", title_fs=10.0, sub_fs=8.15)

    # Arrows cleanly positioned in gaps
    arrow(ax, 6.75, 7.35, 8.65, 7.35, label="M_AXI_GP0", lx=7.65, ly=7.80)
    arrow(ax, 13.85, 7.10, 15.10, 6.20, label="S_AXI_LITE", lx=14.45, ly=7.15)
    arrow(ax, 15.10, 3.90, 13.85, 3.00, label="MM2S / S2MM", lx=14.50, ly=3.95)
    arrow(ax, 8.65, 2.15, 6.75, 2.15, label="S_AXI_HP0", lx=7.65, ly=2.60)
    arrow(ax, 21.10, 6.10, 22.55, 6.10, label="M_AXIS_MM2S\n(s_axis)", lx=21.82, ly=6.80, color="#166534")
    arrow(ax, 22.55, 4.15, 21.10, 4.15, label="S_AXIS_S2MM\n(m_axis)", lx=21.82, ly=3.45, color="#1b4965")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "diag3_pynqz2_soc.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig5_hardware_breakdown():
    """Three-panel measured verification figure: SoC utilization, SAIF power breakdown, PYNQ-Z2 per-class metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=300)

    ax = axes[0]
    blocks = ["SSAN Core", "AXI SMC", "AXI DMA", "AXI Periph"]
    luts = [13560, 2032, 1285, 377]
    ffs = [8835, 2796, 1677, 484]
    x = np.arange(len(blocks))
    w = 0.36
    b1 = ax.bar(x - w/2, luts, w, label="LUTs (Total: 17,270)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + w/2, ffs, w, label="Flip-Flops (Total: 13,825)", color="#ff7f0e", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(blocks, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Resource Count", fontweight="bold")
    ax.set_ylim([0, 16200])
    ax.set_title("(a) Routed PYNQ-Z2 SoC Breakdown", fontweight="bold", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 220, f"{int(bar.get_height()):,}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax = axes[1]
    p_cats = ["Clocks", "Logic", "Signals", "BRAM", "DSP", "Total PL Dyn"]
    p_vals = [26.0, 15.0, 14.0, 8.0, 0.0, 63.0]
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#b07aa1", "#999999", "#1f77b4"]
    x2 = np.arange(len(p_cats))
    bars = ax.bar(x2, p_vals, width=0.58, color=colors, edgecolor="black")
    ax.axhline(y=330.0, color="#d62728", linestyle="--", lw=1.8, label="Base Paper PL Dyn (330.0 mW)")
    ax.set_xticks(x2)
    ax.set_xticklabels(p_cats, rotation=20, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Power (mW)", fontweight="bold")
    ax.set_ylim([0, 365])
    ax.set_title("(b) 2-Vec SAIF PL Dyn. Power (99.71% Nets)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f"{bar.get_height():.0f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax = axes[2]
    classes = ["Normal", "SVEB", "VEB", "Fusion"]
    prec = [99.51, 92.57, 97.79, 83.33]
    rec = [99.61, 89.73, 97.72, 82.80]
    f1 = [99.56, 91.13, 97.75, 83.07]
    x3 = np.arange(len(classes))
    w3 = 0.26
    ax.bar(x3 - w3, prec, w3, label="Precision", color="#4e79a7", edgecolor="black")
    ax.bar(x3, rec, w3, label="Recall", color="#f28e2b", edgecolor="black")
    ax.bar(x3 + w3, f1, w3, label="F1-Score", color="#2ca02c", edgecolor="black")
    ax.set_xticks(x3)
    ax.set_xticklabels(classes, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_ylim([75, 106.5])
    ax.set_title("(c) Physical PYNQ-Z2 Per-Class Metrics", fontweight="bold", fontsize=10)
    ax.legend(loc="upper center", fontsize=7.8, ncol=3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for xi, val in zip(x3 + w3, f1):
        ax.text(xi, val + 0.5, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_hardware_breakdown.png"), dpi=300, bbox_inches="tight")
    plt.close()


def make_fig3_base_comparison():
    """Consistent cross-study PYNQ-Z2 FPGA comparison against Sensors 2026 Base Paper [19]."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9), dpi=300)

    # Panel (a): PYNQ-Z2 FPGA vs PYNQ-Z2 FPGA classification scores
    ax = axes[0]
    metrics = ["Overall Acc", "Macro F1", "Normal F1", "SVEB F1", "VEB F1", "Fusion F1"]
    base_fpga = [99.02, 89.63, 99.34, 88.61, 96.42, 74.16]
    ours_fpga = [99.08, 92.88, 99.56, 91.13, 97.75, 83.07]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w/2, base_fpga, w, label="Base Paper QCSNN [19] (PYNQ-Z2 FPGA, 80/20 split)", color="#7f7f7f", edgecolor="black")
    b2 = ax.bar(x + w/2, ours_fpga, w, label="Proposed Po2-SSAN (PYNQ-Z2 Live, 70/10/20 split)", color="#2ca02c", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=16, ha="right", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_ylim([68, 106.5])
    ax.set_title("(a) PYNQ-Z2 FPGA Classification Metrics (Cross-Study)", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # Panel (b): FPGA Hardware Resources, Power, and Latency
    ax = axes[1]
    hw_metrics = ["DSPs Used", "SoC PL Dyn\nPower (mW)", "2-Vec SAIF PL\nPower (mW)", "Board DMA+PL\nLatency (ms)", "BRAM18 Eq.\n(SoC)"]
    base_hw = [220.0, 330.0, 330.0, 11.54, 188.0]
    ours_hw = [0.0, 121.0, 63.0, 3.11, 68.0]
    x2 = np.arange(len(hw_metrics))
    b3 = ax.bar(x2 - w/2, base_hw, w, label="Base Paper QCSNN (PYNQ-Z2) [19]", color="#d62728", edgecolor="black")
    b4 = ax.bar(x2 + w/2, ours_hw, w, label="Proposed Po2-SSAN (PYNQ-Z2 RTL)", color="#1f77b4", edgecolor="black")
    ax.set_xticks(x2)
    ax.set_xticklabels(hw_metrics, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Count / mW / ms (Lower = Better)", fontweight="bold")
    ax.set_ylim([0, 368])
    ax.set_title("(b) PYNQ-Z2 Hardware Resources, Power & Latency", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in b3:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, f"{bar.get_height():.2f}" if bar.get_height() < 20 else f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.5)
    for bar in b4:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4, f"{bar.get_height():.2f}" if bar.get_height() < 20 and bar.get_height() > 0 else f"{bar.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_base_paper_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_diag1_architecture()
    make_diag2_rtl_microarch()
    make_diag3_pynqz2_soc()
    make_fig3_base_comparison()
    make_fig5_hardware_breakdown()
    for fname in [
        "fig1_training_validation_curves.png",
        "fig2_test_confusion_matrix.png",
        "fig4_roc_curves.png",
    ]:
        shutil.copy2(os.path.join(RES_FIG_DIR, fname), os.path.join(FIG_DIR, fname))
    print("[+] Regenerated all clean diagrams in final_ready/paper/figures/")
