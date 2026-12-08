# Po2-SSAN: Supervisor Verification & Publication Package

**Title:** *Zero-DSP Power-of-Two Spiking Self-Attention Network with Dynamic Temporal Cascade for Real-Time ECG Arrhythmia Classification on PYNQ-Z2 FPGA*

This repository contains the complete, self-contained verification, hardware synthesis, physical PYNQ-Z2 deployment, and manuscript source package for independent faculty verification and IEEE journal submission.

---

## 1. Repository Structure

```text
final_ready/
├── build_splits_and_train.py       # 70/10/20 MIT-BIH split + 2-phase BN-folded Po2-QAT (50 epochs)
├── export_and_verify_cpu.py        # Pure-integer Q4.4/Q8.8 .hex export & 20,114-beat CPU verification
├── run_ablations.py                # Reproduces Table XVI (DTC margins, t=2 vs t=4, SSA & RR bypass)
├── generate_publisher_proof.py     # 1,000-resample 95% bootstrap CIs & proof figures
├── requirements.txt                # Python dependencies
├── PUBLICATION_CHECKLIST.md        # Pre-submission author metadata & journal upload checklist
├── data/
│   ├── mitbih_70_10_20_splits.npz  # Frozen stratified splits (70,422 / 10,053 / 20,114 beats, seed=42)
│   └── test_dataset_q4_4.npz       # Pre-quantized Q4.4 INT8 test packets (20,114 held-out beats)
├── models/
│   ├── best_ssan_po2_qat.pth       # Frozen BatchNorm-folded Po2-QAT PyTorch checkpoint
│   ├── ssan_po2_int_params.npz     # Integer weights, biases, and hardware shift constants
│   └── model_classical_ssan_weights.hex # 48,720 INT8 Po2 weights in unified hex format
├── rtl/
│   ├── ssan_accelerator_top.v      # 1,320-line synthesizable Verilog-2001 accelerator (0 DSPs)
│   ├── ssan_layer_params.vh        # Compile-time shift, threshold, and DTC margin parameters
│   ├── *.hex                       # 20 $readmemh layer ROM initialization files
│   ├── tb_ssan_accelerator.v       # 100-vector balanced xsim parity testbench
│   ├── tb_ssan_saif.v              # 2-vector post-route SAIF activity testbench
│   ├── test_vectors.hex            # 100 Q4.4 test inputs (25 per class: N, S, V, F)
│   ├── expected_outputs.hex        # 100 golden 32-bit packed output words
│   ├── create_ssan_bd.tcl          # Vivado 2018.2 PYNQ-Z2 block design (PS7 + AXI DMA + SmartConnect)
│   ├── build_pynqz2_bitstream.tcl  # Out-of-context + SoC synthesis, P&R, bitstream script
│   ├── run_standalone_saif.tcl     # Post-route xsim SAIF simulation script
│   ├── apply_saif_power.tcl        # Vivado report_power with SAIF annotation (UG907)
│   ├── ssan_pynqz2_top.bit/.hwh    # Routed PYNQ-Z2 bitstream & hardware handoff (100.0 MHz, WNS=+0.162 ns)
│   ├── xsim_beat_results.csv       # Verified 100/100 bit-exact xsim parity log
│   └── *.rpt                       # Vivado 2018.2 timing, utilization, and power proof reports
├── pynq_board/
│   ├── pynq_z2_tester.py           # Self-contained PYNQ Linux DMA verification script (20,114 beats)
│   ├── ssan_pynqz2_top.bit/.hwh    # Physical FPGA bitstream & HWH
│   ├── model_classical_ssan_weights.hex
│   └── test_dataset_q4_4.npz       # Exact same 20,114 held-out test packets
├── results/
│   ├── complete_publisher_proof.json
│   ├── ablation_results.json
│   ├── cpu_evaluation_metrics.json
│   ├── training_history.json
│   ├── base_paper_comparison_table.{csv,md}
│   └── figures/
└── paper/
    ├── main.tex                    # Complete 15-page IEEE LaTeX manuscript
    ├── references.bib              # 40 verified IEEE BibTeX entries
    ├── main.pdf                    # Compiled LaTeX PDF (15 pages, 0 errors)
    ├── main.docx                   # Editable Microsoft Word manuscript (356 OMML equations, 0 errors)
    ├── main_word.pdf               # Word COM PDF export (15 pages)
    ├── build_word_doc.py           # Reproducible LaTeX -> native OMML Word builder
    ├── build_paper_diagrams.py     # Result plots generator
    ├── *.pptx                      # Editable PowerPoint sources for Fig. 1–Fig. 3
    └── figures/*.png               # All 8 manuscript figures (300 DPI)
```

---

## 2. Independent Verification Commands

### Step 1 — Verify Python Pure-Integer Accuracy, PyTorch Parity & Ablations (`20,114` Test Beats)
```bash
pip install -r requirements.txt
python export_and_verify_cpu.py
python run_ablations.py
python generate_publisher_proof.py
```
Expected verified metrics:
- **PyTorch Po2-QAT vs. Pure-Integer CPU agreement:** `99.821%`
- **Pure-Integer CPU (`DTC_MARGIN_Q8 = 256`):** `99.13%` Accuracy (`95% CI: [99.00%, 99.26%]`), `93.14%` Macro F1 (`95% CI: [91.88%, 94.33%]`), `87.80%` Early Exit (`149,980` avg cycles = `1.500 ms` @ `100 MHz`).
- **Ablation (`results/ablation_results.json`):** Reproduces `Table XVI` (including `No-DTC Full t=4`: `93.61%` Macro F1; `DTC Δ=512`: `93.65%` Macro F1 with `22` S1 misses).

### Step 2 — Inspect Vivado 2018.2 Timing, Utilization, SAIF Power & `xsim` Bit-Exact Logs
All raw tool outputs are stored verbatim in `rtl/`:
- **Timing Closure (100.0 MHz):** `rtl/soc_timing_summary_routed.rpt` (`WNS = +0.162 ns`, `WHS = +0.020 ns`, `0 / 38,273` failing endpoints) and `rtl/standalone_timing.rpt` (`WNS = +0.244 ns`, `0 / 19,828` failing).
- **Zero-DSP Hardware Utilization:** `rtl/soc_utilization_routed.rpt` (`17,270` LUT, `13,825` FF, `34` BRAM tiles / `68` 18K eq., `0 / 220` DSP48E1) and `rtl/standalone_utilization.rpt` (`13,028` LUT, `8,864` FF, `32` BRAM tiles / `64` 18K eq., `0 / 220` DSP48E1).
- **Power Reports:** `rtl/soc_power_routed.rpt` (`121.0 mW` PL dynamic vectorless, `1.794 W` total on-chip) and `rtl/standalone_saif_power.rpt` (`63.0 mW` 2-vector SAIF PL dynamic, `30,185 / 30,273 = 99.71%` net match, High confidence).
- **RTL Parity (`xsim`):** `rtl/xsim_beat_results.csv` (`100 / 100` balanced beats bit-exact against `rtl/expected_outputs.hex`: `135,300` cycles early exit, `255,622` cycles full `t=4`).

### Step 3 — Run on Physical PYNQ-Z2 Silicon (`20,114` Held-Out Beats)
Copy `pynq_board/` to the PYNQ-Z2 board and execute:
```bash
cd /home/xilinx/pynq_board
sudo python3 pynq_z2_tester.py
```
Measured physical board result reported in manuscript: `99.08%` Accuracy, `92.88%` Macro F1 (`N: 99.56%`, `SVEB: 91.13%`, `VEB: 97.75%`, `Fusion: 83.07%`), `87.74%` Early Exit (`~150,051` cycles = `1.501 ms` board-weighted PL core), `3.1129 ms/beat` inner DMA+PL latency (`303.8 beats/s` outer wall-clock loop).

### Step 4 — Recompile Manuscript (`LaTeX` & `Word`)
From `paper/`:
```bash
pdflatex main.tex
pdflatex main.tex
python build_word_doc.py
```
