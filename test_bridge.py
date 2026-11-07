"""Checks of the G4CMP bridge: exact energy/number bookkeeping and the unit chain.
Run (from this folder): python -m pytest test_bridge.py -v"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import g4cmp_bridge as B  # noqa: E402
import tdgl  # noqa: E402
from kinetic import spatial as SP  # noqa: E402
from kinetic import zerod as Z  # noqa: E402
from kinetic.materials import KB, NBN_LIKE, WSI  # noqa: E402


def test_0d_injection_exact():
    """Energy and phonon number both land exactly, also between grid bins."""
    g = Z.make_grid(Z.KineticParams(dE=0.2, E_max=10.0))
    s = Z.equilibrium(g, 0.3)
    wp = g.beta * g.Om**2 * g.dE
    for Om in (4.0, 4.07, 7.31):
        s2 = B.inject_phonons_0d(g, s, Om, 0.01)
        dU = float(jnp.sum(wp * g.Om * (s2.n - s.n)))
        dN = float(jnp.sum(wp * (s2.n - s.n)))
        assert abs(dU - 0.01) < 1e-14 and abs(dN - 0.01 / Om) < 1e-14


def test_spatial_injection_exact():
    """Hits on a mesh: the film's phonon energy rises by exactly the sum of the hit energies."""
    sites, areas, L = SP.rect_mesh(8, 4, h=0.5)
    km = SP.build_mesh(areas, np.ones(len(areas), bool), L, L, np.ones(len(areas)), dE=0.5, E_max=10.0)
    s = SP.equilibrium(km)
    E = np.array([0.3, 0.05, 0.11])
    s2 = B.inject_phonons(km, s, sites, [5.0, 6.3, 12.0], E, [[1.0, 1.0], [2.2, 0.4], [3.5, 1.5]], radius=0.7)
    dU = float(SP.energies(km, s2)[1] - SP.energies(km, s)[1])
    assert abs(dU - E.sum()) < 1e-12


def test_unit_chain():
    """The kinetic energy unit is 2 N_0 (k_B T_c)^2 d xi^2 (N_0 both spins, = 4 N(0) per spin: Vodolazov's E_0),
    derived independently of the 2T matching that spatial.build_mesh uses."""
    for mat in (WSI, NBN_LIKE):
        sites, areas, L = SP.rect_mesh(3, 3)
        km = SP.build_mesh(areas, np.ones(9, bool), L, L, np.ones(9), dE=0.5, E_max=10.0, **mat.mesh_kwargs())
        u = B.Units.of(mat, km)
        N0 = 3 * mat.gamma_S / (np.pi**2 * KB**2)                             # 1/(J m^3), both spins
        unit_J = 2 * N0 * (KB * mat.T_c) ** 2 * mat.d_nm * 1e-9 * (mat.xi_nm * 1e-9) ** 2
        E_meV = 3.0
        assert abs(float(u.energy(E_meV)) / (E_meV * 1.602176634e-22 / unit_J) - 1) < 1e-10
        assert abs(float(u.omega(u.kTc_meV)) - 1) < 1e-12


def test_csv_round_trip(tmp_path):
    p = tmp_path / "hits.csv"
    p.write_text("event,t_ns,x_nm,y_nm,E_meV\n0,0.1,1,2,3\n1,0.2,4,5,6\n0,0.3,7,8,9\n")
    h = B.select_event(B.read_hits(p), 0)
    assert np.allclose(h["E_meV"], [3, 9]) and np.allclose(h["t_ns"], [0.1, 0.3])


def test_bundled_tdgl_is_used():
    """The modified pyTDGL in this folder (JAX solver, thermal coupling), not a pip-installed tdgl."""
    assert Path(tdgl.__file__).resolve().parent == HERE / "tdgl"
    from tdgl.solver.jax_solver import run_tdgl_scan_from_ops  # noqa: F401
    from tdgl.thermal.model import joule_power_density  # noqa: F401
