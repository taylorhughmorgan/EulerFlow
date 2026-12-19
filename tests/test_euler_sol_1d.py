#!/usr/bin/env python
"""Unit tests for the 1D Euler finite-volume discretization."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from eulerflow.euler_sol_1d import EulerSol


@pytest.mark.parametrize("order", [0, 1, 2])
def test_uniform_state_is_stationary(order):
    grid = np.linspace(0.1, 2.0, 80)
    rho0 = 1.2 * np.ones_like(grid)
    v0 = np.zeros_like(grid)
    p0 = 1.0 * np.ones_like(grid)
    es = EulerSol(grid, order=order, gamma=1.4)
    y0 = es.create_ics(rho0, v0, p0)
    rhs = es(0.0, y0)
    assert np.allclose(rhs, 0.0, atol=1e-10)


def test_dt_scaling():
    grid = np.linspace(0.1, 2.0, 41)
    rho0 = np.ones_like(grid)
    v0 = np.zeros_like(grid)
    p0 = np.ones_like(grid)
    es = EulerSol(grid, order=0)
    y0 = es.create_ics(rho0, v0, p0)
    dt1 = es.calc_dt(y0, cfl=0.5)
    assert dt1 > 0.0
    # doubling grid resolution should halve dt
    grid2 = np.linspace(0.1, 2.0, 81)
    es2 = EulerSol(grid2, order=0)
    y02 = es2.create_ics(np.ones_like(grid2), np.zeros_like(grid2), np.ones_like(grid2))
    dt2 = es2.calc_dt(y02, cfl=0.5)
    assert np.isclose(dt1, 2.0 * dt2, rtol=1e-10)


def test_sod_shock_tube_remains_physical_and_captures_shock():
    x = np.linspace(0.0, 1.0, 200)
    rho = np.where(x < 0.5, 1.0, 0.125)
    u = np.zeros_like(x)
    p = np.where(x < 0.5, 1.0, 0.1)
    bcs = {'rho': ['reflective', 'reflective'],
           'u': ['reflective', 'reflective'],
           'e': ['reflective', 'reflective']}
    es = EulerSol(x, order=0, gamma=1.4, bcs=bcs)
    y0 = es.create_ics(rho, u, p)
    dt = es.calc_dt(y0, cfl=0.4)
    res = solve_ivp(es, [0.0, 0.1], y0, method='RK45',
                    max_step=dt, rtol=1e-5, atol=1e-8)
    assert res.success
    rho_f, u_f, _e_f, p_f = es.conv_to_primitive(res.y[:, -1:])
    rho_f, u_f, p_f = rho_f[:, 0], u_f[:, 0], p_f[:, 0]
    assert np.all(np.isfinite(rho_f))
    assert np.all(rho_f > 0.0)
    assert np.all(p_f > 0.0)
    # Right-moving shock should have steepened and moved into the right state
    low_pressure_idx = np.where(p_f < 0.5 * np.max(p_f))[0]
    assert len(low_pressure_idx) > 0
    # Right-moving shock has propagated into the right half of the domain
    idx_shock = np.where(p_f > 0.11)[0][-1]
    assert x[idx_shock] > 0.5
