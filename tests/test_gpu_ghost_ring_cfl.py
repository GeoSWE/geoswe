"""[GPU] A ghost ring leaves the CFL reduction inside the fused step.

The fused step reduces the next step's wave speed while it writes the state, which is exact
as long as nothing else changes an active cell before the next residual. The ghost ring of
``GEOSWE_RING_ETA`` and ``GEOSWE_RING_BC`` writes ghost cells only, and the reduction skips
those. A run with a ring was sent to the standalone pass all the same, the 3 m benchmark
among them: one more pass over all cells, about 11 % of a step on an H100.

One small case is replayed for every kind of ring with the three ways to reduce the wave
speed (fused, early, standalone). The log line has to name the way asked for, and the state
and the maximum depth have to be the same bytes. A drain does change active cells, so it
still has to switch the fused reduction off.

Skipped automatically when no GPU is usable. The work runs in a subprocess with
GEOSWE_BACKEND=cupy (the suite's conftest pins the numpy backend).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu
pytest.importorskip("cupy")

SRC = Path(__file__).resolve().parents[1] / "src"

_SCRIPT = r'''
import os
import re
import numpy as np
import cupy as cp
from geoswe import Mesh2D, Config, Solver2D, CompressedSolver, RainfallForcing
import geoswe.compressed_solver as CS

NX, NY, NGH, DX, T_END = 48, 40, 4, 3.0, 90.0
xi = np.arange(NX)[:, None]; yj = np.arange(NY)[None, :]
bed = 0.08 * (yj - 14) + 0.3 * np.sin(0.4 * xi) * np.cos(0.3 * yj)       # sea on one side, land on the other
mask = (yj >= 4) & (yj < 36) & (xi >= 3) & ~((xi > 30) & (yj > 24))      # an L: its edge crosses both
h0 = np.maximum(0.3 - bed, 0.0) + 0.6 * np.exp(-((xi - 16) ** 2 + (yj - 16) ** 2) / 20.0)

# the final state is local to run_cached: keep what its step loop leaves behind
kept = {}
_loop = CS._step_loop


def keep(st, **kw):
    out = _loop(st, **kw)
    kept["q"] = [cp.asnumpy(kw[k]) for k in ("q0", "q1", "q2")]
    return out


CS._step_loop = keep
CS._write_depth_tifs = lambda *a, max_h_flat, **kw: kept.update(max_h=cp.asnumpy(max_h_flat))


def save(name, drain=False):
    s = Solver2D(Mesh2D(nx=NX, ny=NY, dx=DX, dy=DX, ngh=NGH),
                 Config(dtype="float32", friction="manning", manning_n=0.03, bc_x="fall", bc_y="fall"),
                 np.stack([h0, 0 * h0, 0 * h0]), bed.copy())
    s.set_inside_mask(cp.asarray(np.broadcast_to(mask, (NX, NY))))
    c = CompressedSolver.from_dense(s, say=None)
    c.set_rain(RainfallForcing(time_s=[0.0], rate_mm_h=[80.0]))
    if drain:
        c.set_drain(dict(idx=cp.nonzero(c.is_active != 0)[0][::50].astype(cp.int32), h_tgt=0.05))
    c.save_cache(name)


RING = {"dry": {},
        "extrapolate": dict(GEOSWE_RING_BC="extrapolate"),
        "stage": dict(GEOSWE_RING_ETA="0.3"),
        "hybrid": dict(GEOSWE_RING_ETA="0.3", GEOSWE_RING_BC="hybrid"),
        "stage_uv": dict(GEOSWE_RING_ETA="0.3", GEOSWE_RING_BC="stage_uv")}
CFL = {"fused": {},
       "early": dict(SWE_FLAT_FUSE_CFL="0", SWE_FLAT_CFL_EARLY="1"),
       "standalone": dict(SWE_FLAT_FUSE_CFL="0")}
SAYS = {"fused": "CFL fused into the update", "early": "CFL kernel at end of step",
        "standalone": "dt reduction blocking"}


def replay(cache, ring, cfl):
    """The state and maximum depth, the number of steps, and the way the log names."""
    env = {**RING[ring], **CFL[cfl]}
    os.environ.update(env)
    log = []
    try:
        CS.run_cached(cache, t_end=T_END, frame_every_s=0.0, out_dir="out", bench=True, say=log.append)
    finally:
        for k in env:
            del os.environ[k]
    text = "\n".join(log)
    way = [w for w, line in SAYS.items() if line in text]
    assert len(way) == 1, text
    if ring == "hybrid":        # the edge of the case has to cross water and land
        n = [int(v) for v in re.search(r"HYBRID: (\d+) land .* (\d+) water", text).groups()]
        assert min(n) > 10, n
    return kept["q"] + [kept["max_h"]], int(re.findall(r"DONE .* steps=(\d+)", text)[-1]), way[0]


def same(a, b):
    return all(x.tobytes() == y.tobytes() for x, y in zip(a, b))


os.makedirs("out", exist_ok=True)
save("case"); save("case_drain", drain=True)

ref = {}
for ring in RING:
    ref[ring], steps, way = replay("case", ring, "standalone")
    assert way == "standalone" and steps > 100, (ring, way, steps)
    assert all(np.isfinite(a).all() for a in ref[ring]), ring
    for cfl in ("fused", "early"):
        out, n, way = replay("case", ring, cfl)
        assert way == cfl, f"ring={ring}: asked for the {cfl} reduction, the run used the {way} one"
        assert n == steps and same(out, ref[ring]), f"ring={ring}: {cfl} differs from standalone"
    print(f"ring={ring}: {steps} steps, the same bytes with the three reductions")
for a in RING:                  # the rings do something, so the comparison above is not empty
    for b in RING:
        assert a == b or not same(ref[a], ref[b]), (a, b)

out, n, way = replay("case_drain", "extrapolate", "fused")
assert way == "standalone", f"a drain changes active cells, but the run used the {way} reduction"
assert same(out, replay("case_drain", "extrapolate", "standalone")[0])
assert not same(out, ref["extrapolate"])
print("a drain still switches to the standalone reduction")
print("OK")
'''


def test_a_ghost_ring_keeps_the_fused_cfl(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SWE_", "GEOSWE_", "CFL_"))}      # the script sets these itself
    env["GEOSWE_BACKEND"] = "cupy"
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", _SCRIPT], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or "OK" not in r.stdout:
        pytest.fail(f"ghost ring and CFL reduction\nSTDOUT:\n{r.stdout[-3000:]}\n"
                    f"STDERR:\n{r.stderr[-3000:]}")
