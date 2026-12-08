# Base Paper vs. Proposed Po2-SSAN (Verified Measured Results)

| Metric | Base Paper (Sensors 2026) | Proposed Po2-SSAN (Measured) | Improvement |
| :--- | :---: | :---: | :---: |
| **Model Parameters** | 65539 | **49070** | 25.1% fewer params |
| **Weight Quantization** | INT8 (Multiplier) | **Po2 INT8 (+/-2^k Bit-Shift)** | 0 Multipliers |
| **DSP48E1 Slices (PYNQ-Z2)** | 220 / 220 (100%) | **0 / 220 (0%)** | 100% DSP Elimination |
| **LUTs (Standalone Accel / SoC)** | 19580 (36.8%) | **13028 (Accel) / 17270 (SoC)** | Lower Logic Footprint |
| **Flip-Flops (Standalone / SoC)** | 23646 (22.2%) | **8864 (Accel) / 13825 (SoC)** | Lower Register Footprint |
| **BRAM 18K Equivalent** | 188 / 280 (67.1%) | **64 (Accel) / 68 (SoC)** | Major BRAM Savings |
| **Accelerator PL Dynamic Power** | 330.0 mW | **63.0 mW (SAIF-verified)** | 5.2x Lower PL Dynamic Power |
| **Total SoC On-Chip Power** | 2.02 W (Board) | **1.794 W (Vivado Routed)** | PS7 + PL Reported |
| **Per-Beat Latency @ 100 MHz** | 11.54 ms | **1.500 ms (RTL cycles)** | 7.7x Faster |
| **Throughput** | 86.63 beats/s | **666.8 beats/s** | 7.7x Higher |
| **Held-Out Test Accuracy** | 99.02% | **99.13%** | +0.11% |
| **Held-Out Test Macro F1** | 91.10% | **93.14%** | +2.04% |
| **Normal (N) F1-Score** | 99.44% | **99.59%** | +0.15% |
| **SVEB (S) F1-Score** | 89.85% | **92.19%** | +2.34% |
| **VEB (V) F1-Score** | 96.52% | **97.72%** | +1.20% |
| **Fusion (F) F1-Score** | 78.59% | **83.07%** | +4.48% |
| **CPU vs RTL Bit-Exact Parity** | GPU vs FPGA gap (F: -4.43%) | **100/100 (100.00%)** | Zero Quantization Drift |
