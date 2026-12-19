#!/usr/bin/env python
"""Validation of the numerical Sedov blast against the analytic solution."""
import numpy as np
import pytest

from eulerflow import SedovBlast
from eulerflow.taylor_neumann_sedov import TaylorSol


def _strong_blast():
    # A very high pressure ratio keeps the shock strongly supersonic and well
    # inside the validity domain of the strong-shock Sedov solution.
    scale_len = 1.0
    domain_len = 1.5
    r_expl = 0.2
    p_amb = 101325.0
    p_expl = 20000.0 * p_amb
    rho_amb = 1.225
    # Time for the shock to reach r ~ 1.0 m for the corresponding blast energy
    t_fin = 7.835e-5
    blast = SedovBlast(scale_len, domain_len, r_expl, p_expl, t_fin,
                       p0_pa=p_amb, rho0_kgpm3=rho_amb, order=2,
                       relax_factor=0.015, min_n_grid_pts=400)
    blast.solve()
    return blast


@pytest.fixture(scope="module")
def blast_result():
    blast = _strong_blast()
    ts = TaylorSol(rho0_kgpm3=1.225, press0_pa=101325.0, npts=300, gamma=1.4)
    ts.solve(blast.e_expl_j, 1.5)
    return blast, ts


def test_strong_shock_fields_are_finite(blast_result):
    blast, _ts = blast_result
    assert np.all(np.isfinite(blast.rho))
    assert np.all(np.isfinite(blast.u))
    assert np.all(np.isfinite(blast.p))
    assert np.all(blast.rho > 0.0)
    assert np.all(blast.p > 0.0)


def test_strong_shock_front_matches_sedov_radius(blast_result):
    blast, ts = blast_result
    t = blast.t_s[-1]
    r = blast.r_m
    p = blast.p[:, -1]
    r_analytic = ts.r_t(t)
    # Locate the shock by the maximum pressure gradient
    dpdr = np.gradient(p, r)
    r_numeric = r[np.argmax(np.abs(dpdr))]
    assert np.isclose(r_numeric, r_analytic, rtol=0.02)


def test_strong_shock_jump_matches_sedov_solution(blast_result):
    blast, ts = blast_result
    t = blast.t_s[-1]
    gamma = blast.gamma
    d = ts.d_t(t)
    p_shock = 2.0 / (gamma + 1.0) * blast.rho0_kgpm3 * d**2
    u_shock = 2.0 / (gamma + 1.0) * d
    rho_post = (gamma + 1.0) / (gamma - 1.0) * blast.rho0_kgpm3

    # Overpressure behind shock (subtract ambient pressure)
    assert np.isclose(blast.p[:, -1].max() - blast.p0_pa, p_shock, rtol=0.10)
    # Peak gas velocity near shock
    assert np.isclose(blast.u[:, -1].max(), u_shock, rtol=0.10)
    # Density jump is sharp; allow for finite grid resolution
    assert blast.rho[:, -1].max() > 0.75 * rho_post


def test_strong_shock_profile_matches_sedov_solution(blast_result):
    blast, ts = blast_result
    t = blast.t_s[-1]
    r_analytic = ts.r_t(t)
    r = blast.r_m
    p = blast.p[:, -1]
    u = blast.u[:, -1]
    rho = blast.rho[:, -1]

    for xi in (0.85, 0.95):
        rr = xi * r_analytic
        j = np.argmin(np.abs(r - rr))
        rho_a, p_a, v_a = ts.flow_funcs(t, r[j])
        assert np.isclose(p[j], p_a, rtol=0.15)
        assert np.isclose(u[j], v_a, rtol=0.15)
        assert np.isclose(rho[j], rho_a, rtol=0.20)

    # Pressure at the centre is finite and close to the analytic plateau
    j_center = np.argmin(np.abs(r - 0.1 * r_analytic))
    rho_a, p_a, v_a = ts.flow_funcs(t, r[j_center])
    assert np.isclose(p[j_center], p_a, rtol=0.15)
