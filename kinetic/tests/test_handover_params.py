"""The hand-over's 1D wire parameters against the TDGL run (examples/detector/handover.py, --consistent and
the W8-W12 checks)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "detector"))
sys.path.insert(0, str(ROOT))

H = pytest.importorskip("handover")


class FakeRun(dict):
    """The run.npz fields wire_parameters reads."""

    @property
    def files(self):
        return list(self)


def run(material="nbn_like", ratio=None, bias=0.7, width=2.0, tdgl=None):
    r = FakeRun(width=np.array(width), material=np.array(material), bias=np.array(bias))
    if ratio is not None:
        r["bias_terminal"] = np.array(bias * ratio)
    if tdgl is not None:
        r["tdgl"] = np.array(tdgl)
    return r


def codes(warns):
    return {c.split()[0] for c, _ in warns}


def test_consistent_nbn_reproduces_the_paper_set():
    w0, _, _, i0 = H.wire_parameters(run(), consistent=False)
    w1, _, _, i1 = H.wire_parameters(run(), consistent=True)
    for name in ("width", "thickness", "rho", "c", "kappa", "h", "T_c", "T_b"):
        assert getattr(w1, name) == pytest.approx(getattr(w0, name), rel=0.02), name
    assert i1["I_dep"] == pytest.approx(i0["I_dep"], rel=1e-6)
    assert w0.I_c0 is None and w1.I_c0 == pytest.approx(i1["I_dep"])
    assert H.minimum_hotspot_current(w1) == pytest.approx(H.minimum_hotspot_current(w0), rel=0.02)


def test_pytdgl_nbn_bias_has_no_parameter_warning():
    w, _, _, info = H.wire_parameters(run(), consistent=True)
    assert codes(H.parameter_checks(w, info, 0.7 * info["I_dep"])) == set()


def test_modified_tdgl_depairing_in_physical_units():
    """A modified-TDGL run: its depairing ratio (0.253 of GL in J_0 units at T_c/2) becomes 0.253 / 0.3754 = 0.674
    of GL in amperes. At 0.7 of it the NbN-like wire is above I_ss: no W9/W10 (they fired with the old conversion)."""
    from kinetic import vodolazov as VZ
    w, _, _, info = H.wire_parameters(run(ratio=0.253, tdgl="modified"), consistent=True)
    gl = H.wire_parameters(run(), True)[3]["I_dep"]
    assert info["I_dep"] == pytest.approx(0.253 * VZ.physical_current_factor() * gl, rel=1e-6)
    assert info["I_dep"] / gl == pytest.approx(0.674, abs=0.005)
    assert not ({"W9", "W10"} & codes(H.parameter_checks(w, info, 0.7 * info["I_dep"])))
    # without the tdgl field (pyTDGL runs) the ratio is used as is
    _, _, _, info_py = H.wire_parameters(run(ratio=0.253), consistent=True)
    assert info_py["I_dep"] == pytest.approx(0.253 * gl, rel=1e-6)


def test_material_mismatch_and_wsi_parameters():
    w, _, _, info = H.wire_parameters(run("wsi"), consistent=False)
    assert "W8'" in codes(H.parameter_checks(w, info, 0.7 * info["I_dep"]))
    w, _, _, info = H.wire_parameters(run("wsi"), consistent=True)
    assert w.T_c == pytest.approx(3.4) and w.T_b == pytest.approx(0.8)
    warns = codes(H.parameter_checks(w, info, 0.7 * info["I_dep"]))
    assert "W8'" not in warns and "W12" in warns          # TDGL ran with eps0 capped at 1 (natural 3.25)


def test_transfer_uses_the_real_heat_capacity():
    """The hand-over's c(T) puts the 2T run's excess energy (theta 3.56 at constant c) at theta ~ 1.88, below
    T_c, as the 2T enthalpy C_e0 (th^2-1)/2 + C_ph0 (th^4-1)/4 does; --constant-c keeps the old value."""
    w, _, _, _ = H.wire_parameters(run(), consistent=True)
    e = 2.56 * w.c * w.T_b
    assert float(w.temperature(e)) / w.T_b == pytest.approx(1.88, abs=0.01)
    th = float(w.temperature(e)) / w.T_b
    assert H.C_E0 * (th**2 - 1) / 2 + H.C_PH0_WIRE * (th**4 - 1) / 4 == pytest.approx(2.56, rel=1e-6)
    wc, _, _, _ = H.wire_parameters(run(), consistent=True, constant_c=True)
    assert float(wc.temperature(e)) / wc.T_b == pytest.approx(3.56, rel=1e-6)


def test_per_cell_inductance_from_the_wire():
    """--per-cell-L: L_sq(T_b) is Mattis-Bardeen of the wire's own R_sq = rho / d, and I_dep(T_b) is the TDGL
    model's depairing current; off by default."""
    from snspd_readout.analytic import lk_per_square
    w0, _, _, _ = H.wire_parameters(run("wsi"), consistent=True)
    assert w0.L_sq_Tb is None and w0.I_dep0 is None
    w, _, _, info = H.wire_parameters(run("wsi"), consistent=True, per_cell_L=True)
    assert w.L_sq_Tb == pytest.approx(float(lk_per_square(w.rho / w.thickness, w.T_c, w.T_b)), rel=1e-12)
    assert float(w.depairing_current(w.T_b)) == pytest.approx(info["I_dep"], rel=1e-12)


def test_bias_above_depairing():
    w, _, _, info = H.wire_parameters(run(), consistent=True)
    assert "W11" in codes(H.parameter_checks(w, info, 1.01 * info["I_dep"]))
