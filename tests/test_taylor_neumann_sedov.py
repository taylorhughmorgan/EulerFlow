#!/usr/bin/env python
"""Unit tests for the Taylor-von Neumann-Sedov analytical solution."""
import numpy as np
import pytest

from eulerflow.taylor_neumann_sedov import TaylorSol, SelfSimilarSol


@pytest.fixture(scope="module")
def sedov_gamma14():
    return TaylorSol(rho0_kgpm3=1.225, press0_pa=101325.0,
                     npts=400, gamma=1.4)


def test_beta_value(sedov_gamma14):
    # Standard Sedov blast-wave constant for gamma = 1.4
    assert np.isclose(sedov_gamma14.beta, 1.0328, rtol=2e-3)


def test_strong_shock_jump_conditions(sedov_gamma14):
    g = 1.4
    ts = sedov_gamma14
    assert np.isclose(ts.v_profile[0], 2.0 / (g + 1.0), rtol=1e-10)
    assert np.isclose(ts.g_profile[0], (g + 1.0) / (g - 1.0), rtol=1e-10)
    assert np.isclose(ts.z_profile[0], 2.0 * g * (g - 1.0) / (g + 1.0)**2, rtol=1e-10)
    # Normalized profiles equal one at the shock
    assert np.isclose(ts.rho_over_rho1[0], 1.0, rtol=1e-10)
    assert np.isclose(ts.v_over_v1[0], 1.0, rtol=1e-10)
    assert np.isclose(ts.p_over_p1[0], 1.0, rtol=1e-10)
    assert np.isclose(ts.t_over_t1[0], 1.0, rtol=1e-10)


def test_profiles_are_finite_and_bounded(sedov_gamma14):
    ts = sedov_gamma14
    assert np.all(np.isfinite(ts.p_over_p1))
    assert np.all(np.isfinite(ts.rho_over_rho1))
    assert np.all(np.isfinite(ts.v_over_v1))
    assert np.all(ts.p_over_p1 > 0.0)
    assert np.all((ts.rho_over_rho1 >= 0.0) & (ts.rho_over_rho1 <= 1.0 + 1e-10))
    assert np.all((ts.v_over_v1 >= 0.0) & (ts.v_over_v1 <= 1.0 + 1e-10))
    # Pressure remains finite at the centre, with the expected Sedov plateau
    assert np.isfinite(ts.p_over_p1[-1])
    assert 0.25 < ts.p_over_p1[-1] < 0.5
    # The analytic inversion residual should be tiny
    assert ts.toterror < 1e-8


def test_closed_form_satisfies_self_similar_euler_odes():
    # Verify that the closed-form V, G, Z satisfy the continuity, momentum and
    # energy odes of the Sedov problem.
    g = 1.4
    s = SelfSimilarSol(g, 1.0)

    def ln_xi(v):
        return 0.2 * np.log(s.v_rhs(v))

    for v in (0.72, 0.78, 0.82):
        h = 1e-6
        dln_xi = (ln_xi(v + h) - ln_xi(v - h)) / (2.0 * h)
        v_ln = 1.0 / dln_xi
        dln_g = (np.log(s.g_rhs(v + h)) - np.log(s.g_rhs(v - h))) / (2.0 * h) / dln_xi
        dln_z = (np.log(s.z_rhs(v + h)) - np.log(s.z_rhs(v - h))) / (2.0 * h) / dln_xi
        g_xi = s.g_rhs(v)
        z_xi = s.z_rhs(v)

        continuity = (v - 1.0) * dln_g + 3.0 * v + v_ln
        momentum = (v - 1.0) * v_ln + v**2 - 2.5 * v + (z_xi / g) * (2.0 + dln_g + dln_z)
        energy = (v - 1.0) * (dln_g + dln_z) + g * v_ln + (2.0 + 3.0 * g) * v - 5.0
        assert abs(continuity) < 1e-6
        assert abs(momentum) < 1e-6
        assert abs(energy) < 1e-6


def test_blast_radius_and_shock_speed_consistent():
    ts = TaylorSol(npts=100)
    ts.solve(e_blast=1e10, r_domain=20.0)
    t = 0.005
    dt = 1e-7
    dr_dt = (ts.r_t(t + dt) - ts.r_t(t - dt)) / (2.0 * dt)
    assert np.isclose(ts.d_t(t), dr_dt, rtol=1e-5)
    assert ts.r_t(t) > 0.0
    assert ts.d_t(t) > 0.0


def test_solve_generates_valid_fields():
    ts = TaylorSol(npts=200, gamma=1.4)
    ts.solve(e_blast=1e10, r_domain=20.0, debug=False)
    assert np.all(np.isfinite(ts.rho))
    assert np.all(np.isfinite(ts.v))
    assert np.all(np.isfinite(ts.p))
    assert np.all(ts.rho > 0.0)
    assert np.all(ts.p > 0.0)

    t = ts.t_grid[-1]
    r_shock = ts.r_t(t)
    p_shock = 2.0 / (ts.gamma + 1.0) * ts.rho0_kgpm3 * ts.d_t(t)**2

    # Outside the shock the ambient state is unperturbed
    outside = ts.r_grid > 1.05 * r_shock
    if np.any(outside):
        assert np.allclose(ts.p[outside, -1], ts.press0_pa)
        assert np.allclose(ts.rho[outside, -1], ts.rho0_kgpm3)
        assert np.allclose(ts.v[outside, -1], 0.0)

    # Just behind the shock, the analytic strong-shock post-shock state is attained
    r_probe = 0.95 * r_shock
    j = np.argmin(np.abs(ts.r_grid - r_probe))
    expected = ts.flow_funcs(t, ts.r_grid[j])
    assert np.isclose(ts.rho[j, -1], expected[0], rtol=0.05)
    assert np.isclose(ts.p[j, -1], expected[1], rtol=0.05)
    assert np.isclose(ts.v[j, -1], expected[2], rtol=0.05)

    # The centre is finite and has a non-zero blast overpressure
    assert np.isfinite(ts.p[0, -1])
    assert ts.p[0, -1] > ts.press0_pa
    assert np.isclose(ts.p[0, -1] - ts.press0_pa,
                      p_shock * ts.p_over_p1[-1], rtol=0.2)


def test_other_gamma_values():
    for g in (1.2, 5.0 / 3.0):
        ts = TaylorSol(npts=200, gamma=g)
        assert ts.beta > 0.0
        assert np.isclose(ts.v_profile[0], 2.0 / (g + 1.0), rtol=1e-10)
        assert np.isclose(ts.g_profile[0], (g + 1.0) / (g - 1.0), rtol=1e-10)
        assert np.all(np.isfinite(ts.p_over_p1))
        assert np.all(ts.p_over_p1 > 0.0)
