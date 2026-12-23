<p align="center">
  <img src="https://raw.githubusercontent.com/GeoSWE/geoswe/main/docs/images/helene_cascade.gif" alt="Animation of Hurricane Helene rainfall and water depth on three nested GeoSWE domains: CONUS at 30 m, Florida at 10 m, Pinellas County at 3 m" width="720">
</p>

<h1 align="center">GeoSWE</h1>
<p align="center"><b>Geophysical Shallow-Water Engine</b><br>
A GPU finite-volume solver for the full 2D shallow-water equations,<br>
from a 3 m coastal county to the conterminous United States on one multi-GPU node.</p>

<p align="center">
  <a href="https://github.com/GeoSWE/geoswe/actions/workflows/test.yml"><img src="https://github.com/GeoSWE/geoswe/actions/workflows/test.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/GeoSWE/geoswe/actions/workflows/lint.yml"><img src="https://github.com/GeoSWE/geoswe/actions/workflows/lint.yml/badge.svg" alt="lint"></a>
  <a href="https://geoswe.readthedocs.io"><img src="https://readthedocs.org/projects/geoswe/badge/?version=latest" alt="docs"></a>
  <a href="https://github.com/GeoSWE/geoswe/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue.svg" alt="BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD-76b900.svg" alt="NVIDIA and AMD GPUs">
  <a href="https://doi.org/10.5281/zenodo.23198244"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.23198244.svg" alt="DOI"></a>
</p>

*Above: 72 hours of Hurricane Helene (September 2024) simulated by the same code on three nested domains: MRMS rainfall in purple, the water depth gained since the start in color, and the NOAA CO-OPS tide gauges that drive the coastal boundary as stars. The CONUS run has no infiltration or drainage. [Full-resolution video (MP4)](https://github.com/GeoSWE/geoswe/blob/main/docs/images/helene_cascade.mp4).*

---

GeoSWE solves the nonlinear shallow-water equations with a well-balanced HLLC
finite-volume scheme, Manning friction, wetting and drying, rainfall, and an
observation-driven coastal stage boundary. Its distinguishing feature is a
**compressed active-cell mesh**: the cells that matter (land plus a nearshore
band) are packed into flat arrays before the run, so memory and work scale
with the flooded landscape rather than its bounding rectangle. The same
finite-volume kernel runs on the dense grid and on the compressed mesh: at a fixed
state the two give bit-identical residuals, and full runs agree to fp32 round-off at
the wet/dry front. It runs on NVIDIA and AMD GPUs through [CuPy](https://cupy.dev), scales across
GPUs with `mpi4py`, and falls back to NumPy on the CPU for prototyping and CI.

## Highlights

| | |
|---|---|
| **Continental domains on one node** | 72 hours of Hurricane Helene over CONUS at 30 m (8.88 billion active cells) take 8.9 h on eight RTX PRO 6000 GPUs; Florida at 10 m (1.78 billion active cells) takes 6.8 h on four. |
| **Fastest and leanest in a four-code benchmark** | On a 214-million-cell county case, GeoSWE's active-cell configuration has the lowest time per step and GPU memory at every GPU count: 3.5 to 3.9 times faster and 1.5 to 1.9 times leaner than TRITON, the next-fastest code, on 59 % of its cells. Pairwise CSI of the four codes is 0.98 to 0.99. |
| **Compression costs no steps and little depth** | Compressed and dense runs take the same number of steps, and their maximum depths agree to 0.007 cm RMSE. Keeping only the active cells changes the maximum depths on land by 1.1 cm in the standing-tide case and 1.3 cm in the rain-driven case, and by more in the nearshore water at the edge of the active set. |
| **Near-ideal scaling** | About 99 % weak-scaling efficiency on 16 H100 GPUs (10.24 billion cells, two nodes) and on 32 RTX PRO 6000 GPUs (20.48 billion cells, four nodes). |
| **Thin-film accuracy** | On a steady rained slope, the mean depth error is about 1 % for GeoSWE and SynxFlow and 11 to 53 % for TRITON and SERGHEI. |

The application runs are computational demonstrations under stated, uncalibrated settings, not validated flood hindcasts.

## How it compares

<p align="center"><img src="https://raw.githubusercontent.com/GeoSWE/geoswe/main/docs/images/intro_bench.png" alt="Benchmark: per-step wall time versus peak GPU memory per code, and thin-film depth error on a rained slope" width="900"></p>

*(a) Per-step wall time against peak GPU memory per rank for each code's fastest configuration on the 3 m Pinellas County benchmark (1, 2, and 4 GPUs; large marker = 4 GPUs). (b) Depth error against the steady shallow-water reference on a uniformly rained slope.*

Comparison codes: TRITON (commit `ec35bc4`), SERGHEI (commit `39a10f2`), and SynxFlow 1.0.2, all with identical inputs in fp32 at CFL 0.5 on one type of H100 node. Outer boundaries and wet/dry floors differ: the floor is 1e-6 m for GeoSWE, 1 mm for TRITON (its default), and 5 mm for SERGHEI, whose time step collapses at 1 mm. The paper's reproducibility appendix gives builds, decks, and patches.

## How it scales

<p align="center"><img src="https://raw.githubusercontent.com/GeoSWE/geoswe/main/docs/images/scaling.png" alt="Strong scaling, weak scaling, and memory per rank on 1 to 16 H100 GPUs" width="900"></p>

*Dense and flat storage layouts on an everywhere-wet synthetic domain, 640 million cells per GPU, 1 to 16 H100 GPUs across two nodes. The flat layout reaches 15.5x on 16 GPUs in strong scaling and 99.5 % in weak scaling. The default register-capped kernel takes 19 % less time per step and reaches 98.7 % in weak scaling.*

<p align="center"><img src="https://raw.githubusercontent.com/GeoSWE/geoswe/main/docs/images/scaling_frontier.png" alt="Weak scaling on OLCF Frontier at one billion cells per GPU: 1 to 32 GPUs, and 1 to 128 nodes with 1.024 trillion cells" width="900"></p>

*The flat layout on AMD GPUs at OLCF Frontier, one billion cells per GPU (one GCD, half of an MI250X card; eight per node): time per step divided by that of the smallest size, so ideal weak scaling is the dashed line. On 128 nodes, 1.024 trillion cells advance at 162 ms per step: 98.0 % weak-scaling efficiency against one node and 96.7 % against one GPU. A marker is the mean of up to three launches, each timed over one 40-second window; see [`benchmark/frontier_amd`](https://github.com/GeoSWE/geoswe/blob/main/benchmark/frontier_amd/README.md).*

## What is inside

- **Numerics:** HLLC and local Lax-Friedrichs fluxes; the Xia et al. (2017) surface-reconstruction method and Audusse hydrostatic reconstruction for exact lake-at-rest balance over arbitrary bathymetry; first-order, MUSCL, and fifth-order reconstruction; forward Euler and SSP-RK3.
- **Physics:** point-implicit Manning friction, wetting and drying, gridded rainfall, Green-Ampt infiltration, depth sinks, and an inverse-distance-weighted coastal stage ring driven by NOAA CO-OPS gauge records.
- **Compressed active-cell mesh:** static active set chosen from terrain criteria before the run, `int16` neighbor offsets, a two-cell ghost halo, build-once caching, active-cell-balanced multi-GPU partitions, and checkpoint/restart.
- **Backends:** CuPy on NVIDIA GPUs (CUDA) and AMD GPUs (ROCm), with a fused single-kernel time step; `mpi4py` for multi-GPU runs with GPU-aware halo exchange; and a NumPy CPU fallback that runs the same scheme in float64.

## Installation

```bash
# CPU only (NumPy backend): enough for the examples, tests, and docs
pip install geoswe

# GPU on CUDA 12 or CUDA 13 drivers, multi-GPU, GeoTIFF I/O, and forcing readers
# (installs one CuPy build with its CUDA headers; do not add a second CuPy build)
pip install "geoswe[gpu,mpi,io,forcings]"

# The same on an AMD GPU with ROCm 7
pip install "geoswe[gpu-rocm,mpi,io,forcings]"

# From a source checkout (needed for the examples and the bundled terrain)
git clone https://github.com/GeoSWE/geoswe.git && cd geoswe
pip install -e ".[all]"
```

The development version installs straight from the repository:
`pip install "geoswe @ git+https://github.com/GeoSWE/geoswe.git"`.

See the [installation page](https://geoswe.readthedocs.io/en/latest/installation.html) for CUDA and CuPy version notes and the conda environment, and the [AMD GPUs page](https://geoswe.readthedocs.io/en/latest/amd_gpus.html) for ROCm.

## Quick start

A storm on real terrain, from the repository root. The same script runs on the
CPU (about half a minute) and on a GPU (two seconds):

```python
import numpy as np
from geoswe import Mesh2D, Config, Solver2D, RainfallForcing

# terrain and roughness: arrays indexed [x, y], elevations in metres
case = np.load("examples/data/cookcounty_mini.npz")
win = np.s_[336:464, 336:464]                # a 1.3 km window; use np.s_[:, :] on a GPU
bed, manning = case["bed"][win], case["manning"][win]
nx, ny = bed.shape
mesh = Mesh2D(nx=nx, ny=ny, dx=float(case["dx"]), dy=float(case["dy"]))

# 75 mm/h for one hour on a dry bed; water leaves freely at the edges
rain = RainfallForcing(time_s=[0, 3600], rate_mm_h=[75, 0])
cfg = Config(friction="manning", bc_x="fall", bc_y="fall", rainfall_forcing=rain)
solver = Solver2D(mesh, cfg, np.zeros((3, nx, ny)), bed)
solver.set_manning(manning)

solver.run(t_end=2 * 3600)
peak = solver.max_depth()                    # NumPy array (nx, ny), metres
print(f"deepest water {peak.max():.2f} m; {100 * (peak > 0.05).mean():.0f}% of the area reached 5 cm")
```

`Config()` with no arguments is the production scheme of the paper (first-order
HLLC, SRM well balancing, forward Euler, CFL 0.5). The
[flood tutorial](https://geoswe.readthedocs.io/en/latest/flood_tutorial.html) explains each line and adds your own
GeoTIFF terrain, a tide or surge, and the compressed active-cell mesh.

[`examples/`](https://github.com/GeoSWE/geoswe/tree/main/examples) has runnable scripts for 1D and 2D dam breaks, a
lake-at-rest check, rain on a slope, convergence order, multi-GPU scaling, a
rain-driven flood on real terrain with bundled data, and the compressed mesh on
that terrain.

## Reproducing the paper

[`benchmark/`](https://github.com/GeoSWE/geoswe/tree/main/benchmark) holds the GeoSWE-side pipeline for the paper's
benchmark cases: the four-code Pinellas County comparison, the steady sheet-flow
plane, and the synthetic scaling sweep. Each case ships the scripts that
prepare the inputs, run the simulations, and produce the reported numbers; see
[`benchmark/README.md`](https://github.com/GeoSWE/geoswe/blob/main/benchmark/README.md) for data requirements and command
sequences. The Florida and CONUS application pipelines are not part of this
release; they exercise the same solver paths as the Pinellas case.

## Documentation

User guide, configuration reference, the compressed mesh, multi-GPU runs, and
the API reference: **https://geoswe.readthedocs.io** (or build locally with
`pip install ".[docs]" && sphinx-build -b html docs docs/_build`).

## Citing

If you use GeoSWE, please cite it; see [CITATION.cff](https://github.com/GeoSWE/geoswe/blob/main/CITATION.cff). A paper
describing the method, the cross-code benchmark, and the county-to-continent
applications is in preparation.

## Acknowledgments

This material is based upon work supported by the National Science Foundation
under Grant No. 2325631, by a 2025 IDEaS + Cloud Hub award with support from
Microsoft at the Georgia Institute of Technology, and by the U.S. Department of
Energy under Contract No. DE-AC05-00OR22725 through the Genesis Mission project,
in collaboration with Oak Ridge National Laboratory, the Tennessee Valley
Authority, and AMD. Computing resources were provided in part by the Partnership
for an Advanced Computing Environment (PACE) at Georgia Tech and by the Frontier
supercomputer at the Oak Ridge Leadership Computing Facility.

## License

BSD 3-Clause; see [LICENSE](https://github.com/GeoSWE/geoswe/blob/main/LICENSE).
