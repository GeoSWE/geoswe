# Benchmarks and applications

GeoSWE has been benchmarked head-to-head against three established GPU
shallow-water codes on audited-identical inputs, and exercised from county to
continental scale.

## Multi-GPU scaling

On a synthetic uniform domain (so the result isolates the solver and halo from
real-terrain load imbalance), both storage paths scale near-ideally. The sweep
was run on two configurations: 1–16 NVIDIA H100 GPUs across two eight-GPU
nodes, and 1–32 MIG `2g.48gb` slices of RTX PRO 6000 Blackwell GPUs across two
sixteen-slice nodes, which reaches twice the cell count.

- **Weak scaling** (640 M cells per GPU): **99.5 %** efficiency for the compressed path
  at 16 H100 GPUs (**10.24 billion cells**) and **98.8 %** at 32 Blackwell MIG slices
  (**20.48 billion cells**).
- **Strong scaling** (640 M cells in total): **15.5×** at 16 H100 GPUs (96.8 %) and
  **26.5×** at 32 Blackwell slices (82.9 %).
- **Flat-full against dense** (same cells, so this compares the
  [layouts](compressed_mesh.md#three-configurations)): flat-full is **9 %** faster per
  step on one H100 at 640 M cells (42.2 against 46.0 ms) and 26 % faster on one L40S at
  320 M cells (22.6 against 28.4 ms).
- **Register cap:** the H100 numbers above are without the
  [register cap](configuration.md). With it, the default on H100, the compressed path
  takes 19 % less time per step and holds 98.7 % in weak and 93.3 % in strong scaling.

The two machines differ in interconnect and GPU partitioning, so their numbers are not a
per-device comparison.

Reproduce the shape of these curves with `examples/ex05_scaling_bench.py`. See
[multi-GPU & MPI](multigpu_mpi.md).

## Accuracy: four-code comparison

On a 214-million-cell, 3 m Pinellas County benchmark, GeoSWE was compared with
TRITON (ORNL), SynxFlow (HiPIMS lineage), and SERGHEI on identical inputs, in a
standing-tide case (Hurricane Helene) and a rain-driven case (Hurricane Milton), both
with rainfall ×10:

- **Storage layout:** flat-full and dense take the same number of steps, and their
  maximum depths agree to **0.007 cm RMSE** in the standing-tide case.
- **Active set:** flat-active differs from dense by 1.36 cm RMSE in the standing-tide
  case and by 5.97 cm in the rain-driven case, nearly all of it in nearshore water,
  because rain drains across the edge of the active set.
- **Speed and memory:** flat-active has the **lowest time per step and GPU memory at
  every GPU count**: 3.5–3.9× faster per step with 1.5–1.9× less memory per GPU than
  TRITON, the next-fastest code, on 59 % of its cells. On the same cells, GeoSWE dense
  is 1.6–1.7× faster per step than TRITON.
- **Standing-tide agreement:** pairwise CSI of the four codes is 0.983–0.994 at 0.1 m.
- **Rain-driven agreement:** against GeoSWE dense at 0.3 m, SynxFlow scores CSI 0.990
  and 1.4 cm RMSE, and SERGHEI CSI 0.987 and 1.8 cm. TRITON completes this case only in
  its fp64 build.
- **Thin films:** on a steady rained slope, the mean depth error is about 1 % or less for
  GeoSWE and SynxFlow and 11–53 % for TRITON and SERGHEI.

## Applications

72 hours of Hurricane Helene:

| Case | Resolution | Active cells | GPUs | Wall time |
|---|---|---|---|---|
| Pinellas County, FL | 3 m | 125.6 M | 1 × H100 | 3.6 h |
| Florida | 10 m | 1.78 B | 4 × RTX PRO 6000 | 6.8 h |
| CONUS | 30 m | 8.88 B | 8 × RTX PRO 6000, one node | 8.9 h |

Florida and CONUS use the [compressed active-cell mesh](compressed_mesh.md) and can
resume from a checkpoint when a job reaches its time limit. Helene's heavy rain covers
only the Southeast, so the CONUS run tests capacity and workflow, not continental
flooding. The Florida and CONUS pipelines are not included in this release; the Pinellas
benchmark exercises the same solver paths.

```{note}
These results and the full methodology are described in the GeoSWE paper; see
[citing](citing.md). The cross-code benchmark establishes consistency between
independently developed solvers on identical inputs, not validation against
observations, and the application runs are computational demonstrations under
stated, uncalibrated settings, not validated flood hindcasts.
```
