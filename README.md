# BF16 Floating-Point Unit: RTL, Synthesis, and ML Inference Evaluation

A native **bfloat16 (BF16) floating-point unit** in Verilog, built as a drop-in replacement for the OpenCores IEEE-754 single-precision FPU. We designed it, verified it bit-exact against an exact reference model, synthesized it with Synopsys Design Compiler (SAED32), measured power with PrimeTime PX, and used the RTL to run MNIST MLP inference.

UC Riverside CS220 (Fall 2026), Team 5: Deepthi Dayanand, Utkarsh Raj, Scott Peterson.

## Results

Same library, corner and constraints for both designs: SAED32 RVT, SS corner (0.7 V, 125 °C), Synopsys Design Compiler.

| | FP32 baseline (OpenCores) | **Native BF16 (final)** | Change |
|---|---:|---:|---:|
| Clock period at zero slack | 36.00 ns | **7.25 ns** | 4.97× faster clock |
| Max frequency | 27.8 MHz | **137.9 MHz** | |
| Cell area | 113,166 µm² | **17,036 µm²** | −84.9% |
| Leaf cells | 48,897 | 6,123 | −87.5% |
| Logic levels on critical path | 201 | 33 | −83.6% |
| Power, DC estimate | 1,630 µW | 595 µW | −63.5% |
| Power, PrimeTime PX (gate-level VCD) | 6.51 mW | 0.762 mW | see note |
| MNIST MLP accuracy (200-image RTL run) | 98.0% | **98.0%** | no loss |

Both designs keep the same interface, a 4-cycle latency and one operation per cycle. Note: each PrimeTime number uses that design's own gate-level simulation workload (FP32: 4,000-vector regression; BF16: 5,696-vector streaming test), so the two figures are not the same workload.

### Getting from the midterm BF16 design to the final one

The midterm native BF16 FPU closed timing at 8.5 ns. Three optimizations moved the work evenly across the pipeline stages. All of them are bit-exact against the earlier design.

| BF16 FPU | fmax | Cell area | Power (PrimeTime) | Energy/op |
|---|---:|---:|---:|---:|
| Midterm | 8.5 ns / 117.6 MHz | 13,279 | 0.541 mW | 4.60 pJ |
| + two-digit pipelined divider | 7.75 ns / 129.0 MHz | 16,004 | 0.672 mW | 5.21 pJ |
| + pipelined multiplier, add/sub split (**final**) | **7.25 ns / 137.9 MHz (+17.2%)** | 17,036 | 0.762 mW | 5.52 pJ |

In the final design, the path through the divider's first stage limits the clock (6.88 ns). The multiplier (6.23 ns) and the adder/subtractor (5.48 ns) have slack left (`synthesis/bf16_final_p7.25/timing_per_unit.log`).

## Design

- **Baseline**: the OpenCores single-precision FPU by Rudolf Usselmann (`verilog/fpu.v` and submodules). It has a 4-stage pipeline with add, sub, mul, div, i2f and f2i, and all four IEEE rounding modes. The only change is that two simulation-only `$display` blocks are now behind `` `ifdef FPU_LEGACY_TEST_DEBUG ``.
- **Native BF16 FPU** (`verilog/fpu_bf16_wrapper.v`): an 8-bit-significand datapath that does not instantiate the FP32 core.
  - `bf16_addsub_native.v`: normalization and rounding moved into separate pipeline stages.
  - `bf16_mul_native.v`: multiplication split across three stages. Stage 1 does special cases, the 8×8 multiply and the exponent sum. Stage 2 does leading-one detection, alignment, and guard/sticky bits. Stage 3 does rounding, overflow/underflow and packing.
  - `bf16_div_native.v`: two-digit long division. Each 8-bit quotient digit is computed in its own pipeline stage, and rounding happens in the last stage. Older variants (single-stage, restoring) stay available behind `` `define ``s.

## Verification

- **Exact reference models**: rational-arithmetic IEEE-754 binary32 and BF16 oracles in Python (`test_vectors/fp32_golden_model.py`, `test_vectors/bf16_reference.py`).
- **FP32 baseline**: 28 directed and random-constrained cases plus a 4,000-case regression that covers subnormals, overflow and underflow. All pass in RTL and in SDF back-annotated gate-level simulation.
- **BF16**: 12 testbenches, including a 5,696-vector streaming golden test. Equivalence checks for the multiplier and divider (1,868,352 vectors each) show every pipelined variant is bit-exact with the original. The final design passes gate-level simulation at 7.25 ns. VCS logs are in `synthesis/final_verification/`.

## ML inference on the RTL

[`notebooks/CS220_Final_Project.ipynb`](notebooks/CS220_Final_Project.ipynb) (Colab) trains a 784-64-10 MLP on MNIST in PyTorch (96.6% test accuracy). It then runs inference through the **Verilog FPUs** (compiled with Verilator) in three configurations:

| Configuration | Multiply | Accumulate | Accuracy (200 images) | Agreement with FP32 | Logit MAE vs FP32 |
|---|---|---|---:|---:|---:|
| FP32 RTL | FP32 | FP32 | 98.0% | n/a | n/a |
| Mixed precision RTL | BF16 | FP32 | 98.0% | 100% | 0.0093 |
| Native BF16 RTL | BF16 | BF16 | 98.0% | 100% | 0.0555 |

All 2,000 output logits from each RTL configuration match a software model of the same precision, rounding and accumulation order exactly. BF16 adds small numerical error to the logits but did not change a single prediction.

## Repository layout

| Path | Contents |
|---|---|
| `verilog/` | FP32 baseline RTL and native BF16 RTL |
| `test_bench/` | FP32 and BF16 testbenches (RTL and gate-level) |
| `test_vectors/` | Exact reference models, vector generators, vector files |
| `synthesis/` | DC scripts and reports for every run (final design: `bf16_final_p7.25/`) |
| `power/ptpx.tcl` | PrimeTime PX averaged power from the gate-level VCD |
| `scripts/` | One-command wrappers for simulation, synthesis, gate-level sim and power |
| `notebooks/` | MNIST MLP inference on the RTL (Colab) |

## Reproducing the results

Run all commands from the repository root. Synthesis uses 0.1 ns input and output delay and 0.2 ns clock uncertainty. Only the clock period differs between runs. fmax is the shortest period with non-negative setup slack.

```bash
# RTL simulation, FP32 baseline (VCS, falls back to Icarus Verilog)
bash scripts/rtl_sim.sh                 # 28 / 28
bash scripts/rtl_sim.sh regression      # + 4,000 / 4,000

# BF16 suites
bash run_bf16.sh golden                 # exact-oracle vectors through the BF16 FPU
bash run_bf16.sh accuracy               # BF16 vs FP32 error statistics
iverilog -g2012 -o eq.vvp  verilog/bf16_div_native.v test_bench/test_bf16_div_equiv.v && vvp eq.vvp
iverilog -g2012 -o meq.vvp verilog/bf16_mul_native.v test_bench/test_bf16_mul_equiv.v && vvp meq.vvp

# Synthesis -> gate-level simulation -> PrimeTime power
DESIGN=fp32 bash scripts/syn.sh 40 36 32
DESIGN=bf16 TAG=_final bash scripts/syn.sh 7.25
DESIGN=bf16 TAG=_final PERIOD=7.25 bash scripts/netlist_sim.sh   # MODE=zero for zero-delay
DESIGN=bf16 TAG=_final PERIOD=7.25 bash scripts/ptpx.sh
bash scripts/summary.sh
```

Earlier BF16 variants use `DEFINES=BF16_DIV_SINGLE_STAGE`, `BF16_DIV_RESTORING`, `BF16_MUL_SINGLE_STAGE`, or the divider digit sizes `BF16_DIV_D1` / `BF16_DIV_D2`. If the SAED32 cell models are somewhere else, set `SAED32_V=<path>`.

## What did not work

These results stay in `synthesis/` as evidence:

| Experiment | Result |
|---|---|
| Restoring divider (6/6/4 bits per stage) | 30% smaller, but its serial 9-bit subtract chain missed 8.5 ns by 0.22 ns |
| Three-digit divider splits 5/7/4 and 4/6/6 (`bf16_mp575_*`, `bf16_mp466_*`) | Slower (8.4 to 9.1 ns) and about 40% larger. Each DesignWare divider is sized by its 16-bit dividend, so a smaller digit does not make it cheaper |
| 8/8 split with an empty third digit synthesized (`bf16_mp88_*`) | Met 7.25 ns but added 5,535 µm². DC cannot prove `r2 < b` and built an unused third divider, which is now removed when the design is generated |
