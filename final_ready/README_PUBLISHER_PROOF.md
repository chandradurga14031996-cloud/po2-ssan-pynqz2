# Reproducibility & Publisher Verification Package (`final_ready/`)

This folder contains the complete, end-to-end, reproducible codebase, dataset splits, trained Power-of-Two (Po2) quantized weights, bit-exact Verilog RTL, AMD-Xilinx PYNQ-Z2 (`xc7z020clg400-1`) bitstream/handoff, Vivado 2018.2 post-route reports, SAIF switching-activity power verification, publication figures (`300 DPI`), and physical PYNQ-Z2 board evaluation software comparing the **Proposed Po2-SSAN** against the base paper (*Banjo & Ghoraani, MDPI Sensors 2026, 26, 3723*).

---

## 1. Honest Verification Scope

- **Directly Executed & Verified on This Host:**
  1. Stratified `70% / 10% / 20%` per-record, per-class dataset split generation and 50-epoch two-phase BN-folded Po2 Quantization-Aware Training (`build_splits_and_train.py`).
  2. Pure-integer Q4.4/Q8.8 Po2 `.hex` export and full **20,114-beat held-out test set** CPU evaluation (`export_and_verify_cpu.py`) + 1,000-resample bootstrap 95% confidence intervals (`generate_publisher_proof.py`).
  3. **`xsim` 2018.2 Behavioral RTL Simulation:** `100 / 100` bit-exact matches (`0` mismatches) across balanced MIT-BIH test beats (`rtl/xsim_beat_results.csv`).
  4. **`xsim` 2018.2 Post-Route Functional Netlist Simulation (`ssan_funcsim.v`):** `2 / 2` bit-exact matches with SAIF capture (`100%` / `30,185 of 30,273` routed nets matched) for **High-confidence** Vivado SAIF power analysis (`rtl/standalone_saif_power.rpt`).
  5. **Vivado 2018.2 Full PYNQ-Z2 SoC Place & Route + Bitstream (`xc7z020clg400-1` @ `100.0 MHz`):** Timing constraints **MET (`WNS = +0.162 ns`, `0 / 38,273` failing endpoints)**, generating `ssan_pynqz2_top.bit` and `ssan_pynqz2_top.hwh`.
- **Requires Physical PYNQ-Z2 Board:**
  - No physical PYNQ-Z2 board is attached to this host. Hardware execution of `pynq_board/pynq_z2_tester.py` on the Zynq-7020 board using `ssan_pynqz2_top.bit`, `ssan_pynqz2_top.hwh`, and the **exact same** `test_dataset_q4_4.npz` (20,114 held-out beats) is packaged ready-to-run on the board (see Section 5).
  - Note on Total Board Power comparison: Base paper reports `2.02 W` measured on a physical PYNQ-Z2 board, whereas `1.794 W` reported here is Vivado 2018.2 post-route SoC `report_power` (vectorless PS7 + PL on-chip estimate), while standalone PL dynamic power (`63.0 mW` vs `330.0 mW`) is **SAIF-verified at `100%` net match (`30,185 / 30,273`)**.

---

## 2. Base Paper vs. Proposed Po2-SSAN Summary

| Metric | Base Paper (*Sensors* 2026, QCSNN) | Proposed Po2-SSAN (Measured) | Improvement | Source Artifact |
| :--- | :---: | :---: | :---: | :--- |
| **Model Parameters (Folded)** | `65,539` | **`49,070`** (`48,720` `.hex` bytes) | `-25.1%` fewer | `results/cpu_evaluation_metrics.json` |
| **Weight Format** | INT8 (DSP multiply) | **Po2 INT8 (`±2^k` bit-shift)** | Zero multipliers | `models/model_classical_ssan_weights.hex` |
| **DSP48E1 Slices (PYNQ-Z2)** | `220 / 220` (`100%`) | **`0 / 220` (`0%`)** | **100% DSP Elimination** | `rtl/soc_utilization_routed.rpt` |
| **Slice LUTs (Accel / Full SoC)** | `19,580` (`36.80%`) | **`13,028` (Accel) / `17,270` (SoC)** | Lower LUT usage | `rtl/standalone_utilization.rpt`, `rtl/soc_utilization_routed.rpt` |
| **Flip-Flops (Accel / Full SoC)** | `23,646` (`22.22%`) | **`8,864` (Accel) / `13,825` (SoC)** | `-41.5%` (SoC) | `rtl/standalone_utilization.rpt`, `rtl/soc_utilization_routed.rpt` |
| **BRAM (18K Equivalent)** | `188 / 280` (`67.14%`) | **`64` (Accel) / `68` (SoC)** | `-63.8%` (SoC) | `rtl/standalone_utilization.rpt`, `rtl/soc_utilization_routed.rpt` |
| **100 MHz Timing Closure** | PYNQ-Z2 `100 MHz` | **`WNS = +0.162 ns` (`0` failing)** | Timing Met (`0` DSPs) | `rtl/soc_timing_summary_routed.rpt` |
| **PL Dynamic Power** | `330.0 mW` | **`63.0 mW` (SAIF High Conf.)** | **`5.24x` Lower** | `rtl/standalone_saif_power.rpt` |
| **Total On-Chip Power** | `2.02 W` (Measured Board) | **`1.794 W` (Vivado SoC Routed)** | PS7 + PL Estimate | `rtl/soc_power_routed.rpt` |
| **Latency @ 100 MHz** | `11.54 ms` | **`1.500 ms`** (`1.353 ms` early / `2.556 ms` full) | **`7.69x` Faster** | `rtl/xsim_beat_results.csv`, `results/complete_publisher_proof.json` |
| **Throughput @ 100 MHz** | `86.63 beats/s` | **`666.76 beats/s`** | **`7.70x` Higher** | `results/complete_publisher_proof.json` |
| **Held-Out Test Accuracy** | `99.02%` (GPU) | **`99.13%`** (95% CI: `[99.00, 99.26]%`) | **`+0.11%`** | `results/complete_publisher_proof.json` |
| **Held-Out Test Macro F1** | `91.10%` (GPU) / `89.63%` (FPGA) | **`93.14%`** (95% CI: `[91.88, 94.33]%`) | **`+2.04%` (GPU) / `+3.51%` (FPGA)** | `results/cpu_evaluation_metrics.json` |
| **Normal (N) F1-Score** | `99.44%` (GPU) / `99.34%` (FPGA) | **`99.59%`** | **`+0.15%` (GPU) / `+0.25%` (FPGA)** | `results/cpu_evaluation_metrics.json` |
| **SVEB (S) F1-Score** | `89.85%` (GPU) / `88.61%` (FPGA) | **`92.19%`** | **`+2.34%` (GPU) / `+3.58%` (FPGA)** | `results/cpu_evaluation_metrics.json` |
| **VEB (V) F1-Score** | `96.52%` (GPU) / `96.42%` (FPGA) | **`97.72%`** | **`+1.20%` (GPU) / `+1.30%` (FPGA)** | `results/cpu_evaluation_metrics.json` |
| **Fusion (F) F1-Score** | `78.59%` (GPU) / `74.16%` (FPGA) | **`83.07%`** | **`+4.48%` (GPU) / `+8.91%` (FPGA)** | `results/cpu_evaluation_metrics.json` |
| **CPU vs. RTL Parity** | GPU vs FPGA drift (`F: -4.43%`) | **`100 / 100` (`100.00%` Bit-Exact)** | **Zero Drift** | `rtl/xsim_beat_results.csv` |

---

## 3. Dataset Splits (44 Non-Paced MIT-BIH Records, `100,589` Beats Total)

| Split | Normal (`N`) | SVEB (`S`) | VEB (`V`) | Fusion (`F`) | Total Beats | File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train (70%)** | `63,004` | `1,946` | `4,905` | `567` | `70,422` | `data/mitbih_70_10_20_splits.npz` |
| **Validation (10%)** | `9,001` | `275` | `699` | `78` | `10,053` | `data/mitbih_70_10_20_splits.npz` |
| **Held-Out Test (20%)** | `18,001` | `555` | `1,401` | `157` | `20,114` | `data/mitbih_70_10_20_splits.npz`, `data/test_dataset_q4_4.npz` |

---

## 4. Folder Layout

- `data/` — Saved Train/Val/Test split `.npz` and quantized Q4.4 test hardware packets (`test_dataset_q4_4.npz`).
- `models/` — `best_ssan_po2_qat.pth`, `ssan_po2_int_params.npz`, and unified `model_classical_ssan_weights.hex` (`48,720` INT8 bytes).
- `rtl/` — Synthesizable Verilog (`ssan_accelerator_top.v`, `ssan_layer_params.vh`), layer `.hex` ROMs (`hex_roms/`), `tb_ssan_accelerator.v`, `tb_ssan_saif.v`, Vivado scripts (`create_ssan_bd.tcl`, `build_pynqz2_bitstream.tcl`, `run_standalone_saif.tcl`, `apply_saif_power.tcl`), bitstream (`ssan_pynqz2_top.bit`, `ssan_pynqz2_top.hwh`), and all Vivado/`xsim` proof logs.
- `pynq_board/` — Self-contained board deployment kit (`ssan_pynqz2_top.bit`, `ssan_pynqz2_top.hwh`, `model_classical_ssan_weights.hex`, `test_dataset_q4_4.npz`, `pynq_z2_tester.py`).
- `results/` — `training_history.json`, `cpu_evaluation_metrics.json`, `complete_publisher_proof.json`, `base_paper_comparison_table.{csv,md}`, and `figures/fig1..fig4.png` (`300 DPI`).

---

## 5. Reproducing & Running on Physical PYNQ-Z2 Board

1. Copy the entire `final_ready/pynq_board/` directory onto the PYNQ-Z2 board (e.g., `/home/xilinx/pynq_board/`).
2. SSH or open a terminal on the PYNQ-Z2 and run on all `20,114` held-out test beats:
   ```bash
   cd /home/xilinx/pynq_board
   sudo python3 pynq_z2_tester.py
   ```
3. The script programs `ssan_pynqz2_top.bit`, streams each 186-word beat packet over `axi_dma_0`, records measured DMA + PL per-beat latency/throughput/early-exit rate, and writes `pynq_board_results.json` and `pynq_beat_by_beat.csv`.
