"""
test_monitor_stop.py — the monitor subprocess can be stopped when a solve ends
===============================================================================
With monitor=True the runner starts `python -m tdgl.visualize ... monitor`
in its own session. By default it outlives the solve (upstream behaviour:
the plot stays open), which in headless batch runs leaves a process spinning
at full CPU. SolverOptions.monitor_stop_on_exit=True, or TDGL_STOP_MONITOR=1
in the environment, stops it when the run ends.

Linux only (reads /proc to find the monitor by its unique output path).
"""

import os
import signal
import sys
import time
from pathlib import Path

import pytest

import tdgl
from tdgl.geometry import box

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


def monitor_pids(output_path: str):
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"tdgl.visualize" in cmd and output_path.encode() in cmd:
            pids.append(int(proc.name))
    return pids


def solve(tmp_path, name, **options):
    layer = tdgl.Layer(coherence_length=1.0, london_lambda=2.0, thickness=0.1)
    film = tdgl.Polygon("film", points=box(4, 4))
    device = tdgl.Device("square", layer=layer, film=film, length_units="um")
    device.make_mesh(max_edge_length=0.8)
    out = str(tmp_path / f"{name}.h5")
    opts = tdgl.SolverOptions(solve_time=0.5, output_file=out, monitor=True, **options)
    tdgl.solve(device, opts)
    return out


def wait_for(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return cond()


def test_option_stops_monitor(tmp_path, monkeypatch):
    monkeypatch.delenv("TDGL_STOP_MONITOR", raising=False)
    out = solve(tmp_path, "option", monitor_stop_on_exit=True)
    assert wait_for(lambda: not monitor_pids(out)), "monitor still running after the solve"


def test_environment_variable_stops_monitor(tmp_path, monkeypatch):
    monkeypatch.setenv("TDGL_STOP_MONITOR", "1")
    out = solve(tmp_path, "env")
    assert wait_for(lambda: not monitor_pids(out)), "monitor still running after the solve"


def test_default_keeps_monitor_alive(tmp_path, monkeypatch):
    """Upstream behaviour is unchanged unless asked for (then clean up here)."""
    monkeypatch.delenv("TDGL_STOP_MONITOR", raising=False)
    out = solve(tmp_path, "default")
    try:
        assert wait_for(lambda: bool(monitor_pids(out))), "default should keep the monitor running"
    finally:
        for pid in monitor_pids(out):
            os.kill(pid, signal.SIGTERM)
        wait_for(lambda: not monitor_pids(out))
