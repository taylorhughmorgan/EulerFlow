#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-08-26
Description: Solve the 1D Euler equations in cartesian, cylindrical, and polar coordinates using a finite-volume scheme in 1D.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from eulerflow.boundary_conditions import generate_bcs_1d
from eulerflow.jameson_schmidt_turkel import jst_dissip_flux, jst_2nd_order_euler_flux
from math import gamma as gamma_func


def _minmod(a, b):
    """Scalar minmod limiter (vectorized)."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def _mc_slope(q):
    """Monotonized-central (MC) limited slopes on a 1D array.

    The returned array has the same shape as q.  Slopes at the outer ghost
    cells are left at zero.
    """
    slope = np.zeros_like(q)
    d_l = q[1:-1] - q[:-2]
    d_r = q[2:] - q[1:-1]
    slope[1:-1] = _minmod(_minmod(0.5 * (d_l + d_r), 2.0 * d_l), 2.0 * d_r)
    return slope


def _hllc_flux(rho_l, u_l, p_l, rho_r, u_r, p_r, gamma):
    """Vectorized HLLC numerical flux for the 1D Euler equations.

    Returns the three components of the physical interface flux.  A local
    Lax-Friedrichs (Rusanov) flux is used as a fallback if the HLLC star state
    is malformed.
    """
    e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * u_l * u_l
    e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * u_r * u_r

    f_l0 = rho_l * u_l
    f_l1 = rho_l * u_l * u_l + p_l
    f_l2 = u_l * (e_l + p_l)

    f_r0 = rho_r * u_r
    f_r1 = rho_r * u_r * u_r + p_r
    f_r2 = u_r * (e_r + p_r)

    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)

    s_l = np.minimum(u_l - c_l, u_r - c_r)
    s_r = np.maximum(u_l + c_l, u_r + c_r)

    denom = rho_l * (s_l - u_l) - rho_r * (s_r - u_r)
    denom = np.where(np.abs(denom) < 1e-14, -1e-14, denom)
    s_m = (p_r - p_l + rho_l * u_l * (s_l - u_l) - rho_r * u_r * (s_r - u_r)) / denom

    # Star-region states (guard against division by zero in degenerate cells)
    sl_minus_sm = s_l - s_m
    sr_minus_sm = s_r - s_m
    sl_minus_ul = s_l - u_l
    sr_minus_ur = s_r - u_r
    sl_minus_sm_safe = np.where(np.abs(sl_minus_sm) < 1e-30, 1e-30, sl_minus_sm)
    sr_minus_sm_safe = np.where(np.abs(sr_minus_sm) < 1e-30, 1e-30, sr_minus_sm)
    sl_minus_ul_safe = np.where(np.abs(sl_minus_ul) < 1e-30, 1e-30, sl_minus_ul)
    sr_minus_ur_safe = np.where(np.abs(sr_minus_ur) < 1e-30, 1e-30, sr_minus_ur)
    fac_l = rho_l * sl_minus_ul / sl_minus_sm_safe
    fac_r = rho_r * sr_minus_ur / sr_minus_sm_safe

    e_spec_l = e_l / rho_l
    e_spec_r = e_r / rho_r
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        e_spec_star_l = e_spec_l + (s_m - u_l) * (s_m + p_l / (rho_l * sl_minus_ul_safe))
        e_spec_star_r = e_spec_r + (s_m - u_r) * (s_m + p_r / (rho_r * sr_minus_ur_safe))

    ul0, ul1, ul2 = rho_l, rho_l * u_l, e_l
    ur0, ur1, ur2 = rho_r, rho_r * u_r, e_r

    u_star_l0 = fac_l
    u_star_l1 = fac_l * s_m
    u_star_l2 = fac_l * e_spec_star_l
    u_star_r0 = fac_r
    u_star_r1 = fac_r * s_m
    u_star_r2 = fac_r * e_spec_star_r

    f_star_l0 = f_l0 + s_l * (u_star_l0 - ul0)
    f_star_l1 = f_l1 + s_l * (u_star_l1 - ul1)
    f_star_l2 = f_l2 + s_l * (u_star_l2 - ul2)

    f_star_r0 = f_r0 + s_r * (u_star_r0 - ur0)
    f_star_r1 = f_r1 + s_r * (u_star_r1 - ur1)
    f_star_r2 = f_r2 + s_r * (u_star_r2 - ur2)

    def select(fl, f_star_l, f_star_r, fr):
        return np.where(s_l >= 0.0, fl,
                        np.where(s_m >= 0.0, f_star_l,
                                 np.where(s_r >= 0.0, f_star_r, fr)))

    f0 = select(f_l0, f_star_l0, f_star_r0, f_r0)
    f1 = select(f_l1, f_star_l1, f_star_r1, f_r1)
    f2 = select(f_l2, f_star_l2, f_star_r2, f_r2)

    # Rusanov fallback for any non-finite or non-physical star states
    a = np.maximum(np.abs(u_l) + c_l, np.abs(u_r) + c_r)
    rus0 = 0.5 * (f_l0 + f_r0) - 0.5 * a * (ur0 - ul0)
    rus1 = 0.5 * (f_l1 + f_r1) - 0.5 * a * (ur1 - ul1)
    rus2 = 0.5 * (f_l2 + f_r2) - 0.5 * a * (ur2 - ul2)

    bad = (~np.isfinite(f0)) | (~np.isfinite(f1)) | (~np.isfinite(f2)) | \
          (~np.isfinite(f_star_l0)) | (~np.isfinite(f_star_r0)) | \
          (s_l >= s_m) | (s_m >= s_r)
    bad = bad | (f_star_l0 < 0.0) | (f_star_r0 < 0.0)
    f0 = np.where(bad, rus0, f0)
    f1 = np.where(bad, rus1, f1)
    f2 = np.where(bad, rus2, f2)
    return f0, f1, f2


class ShockReachEnd:
    """ Abort the simulation if the shock reaches the end of the domain """
    def __init__(self, 
                 grid : np.array, 
                 order : int, 
                 gamma : float,
                 terminal : bool):
        self.size = grid.size
        self.grid = grid
        self.order = order
        self.gamma = gamma
        self.terminal = terminal
        self.direction = -1

    def __call__(self, t, x):
        """
        Determine if the domain end is reached by looking at rho, U, and E. 
        If the pressure is > 1/2 P_max then abort the simulation.
        """
        rho   = x[0:self.size] / self.grid**self.order             # first block contains rho
        rho_u = x[self.size:2*self.size] / self.grid**self.order   # second block contains rho*U
        rho_e = x[2*self.size:] / self.grid**self.order            # third block contains rho*E

        ## convert to primatives
        u = rho_u / rho
        e = rho_e / rho
        p = rho * (self.gamma - 1) * (e - 0.5 * u**2)
        if p[-1] / p.max() > 0.5:
            return -1.0
        else:
            return 1.0
    

class EulerSol:
    def __init__(self,
                 grid: np.array,                # computational grid
                 order: int=0,                  # order of equations, 0=cartesian, 1=cylindrical/polar, 2=spherical
                 alpha: list=[0.5, 0.5],        # dissipative flux terms for spatial differencing (kept for API compatibility)
                 beta: list=[0.25, 0.5],        # dissipative flux terms for spatial differencing (kept for API compatibility)
                 gamma: float=1.4,              # ratio of specific heats
                 rho_limit: float=1e-6,         # limit density from dropping too low
                 bcs: dict=None
                 ):
        """
        Solve Euler's system of equations describing the behavior of inviscid, compressible flow by reducing to a system of ordinary differential equations.
        """
        if bcs is None:
            bcs = {'rho' : ['gradient:0', 'gradient:0'],
                   'u'   : ['gradient:0', 'gradient:0'],
                   'e'   : ['gradient:0', 'gradient:0']}
        self.grid = np.asarray(grid, dtype=float)
        self.size = self.grid.size
        self.order = order
        self.gamma = gamma
        self.rho_limit = rho_limit
        self.press_limit = np.inf
        self.press_floor = 1e-12

        ## spatial differencing and numerical diffusion coefficients
        self.alpha = alpha
        self.beta  = beta

        ## boundary condition specifications
        self.bcs = bcs
        self._rho_bc = bcs['rho']
        self._u_bc = bcs['u']
        self._e_bc = bcs.get('e', bcs.get('p', ['gradient:0', 'gradient:0']))

        ## setting up ghost grid
        self.dr = float(self.grid[1] - self.grid[0])
        self.ghost_grid       = np.zeros(self.grid.size + 2)
        self.ghost_grid[1:-1] = self.grid
        self.ghost_grid[0]    = self.grid[0] - self.dr
        self.ghost_grid[-1]   = self.grid[-1] + self.dr

        self.ghost_rho = np.ones_like(self.ghost_grid)
        self.ghost_u   = np.zeros_like(self.ghost_grid)
        self.ghost_e   = np.zeros_like(self.ghost_grid)


    def create_ics(self, 
                  rho0: np.array, 
                  v0: np.array, 
                  p0: np.array):
        """ Convert primative variables into initial conditions - W0 """
        ## using equations of state, calculate internal energy
        e0 = p0 / (rho0 * (self.gamma - 1)) + 0.5 * v0**2
        w0 = [rho0 * self.grid**self.order,
              rho0 * v0 * self.grid**self.order,
              rho0 * e0 * self.grid**self.order]
        self.press_limit = p0.max()
        self.press_floor = max(1e-12 * float(np.max(p0)), 1e-30)
        return np.concatenate(w0)
    

    def conv_to_primitive(self, w: np.ndarray):
        """ Convert W results matrix to primative values """
        r = self.grid**self.order
        rho   = w[0:self.size,:].T / r             # first block contains rho
        rho_u = w[self.size:2*self.size,:].T / r   # second block contains rho*U
        rho_e = w[2*self.size:,:].T / r            # third block contains rho*E

        rho = rho.T
        u = rho_u.T / rho
        e = rho_e.T / rho
        p = rho * (self.gamma - 1) * (e - 0.5 * u**2)
        return rho, u, e, p
    

    def conv_state_to_prim(self, w: np.ndarray):
        """ convert a single state vector to primatives: rho, U, E, and P """
        r = self.grid**self.order
        rho   = w[0:self.size] / r             # first block contains rho
        rho_u = w[self.size:2*self.size] / r   # second block contains rho*U
        rho_e = w[2*self.size:] / r            # third block contains rho*E

        u = rho_u / rho
        e = rho_e / rho
        p = rho * (self.gamma - 1) * (e - 0.5 * u**2)
        # apply limits
        p = np.where(p > self.press_limit, self.press_limit, p)
        rho = np.where(rho < self.rho_limit, self.rho_limit, rho)
        return rho, u, e, p


    def calc_dt(self, w: np.ndarray, cfl: float=0.3):
        """ Calculate the maximum time step based on the grid size and max wave speed.
            dt = CFL * dx / max_wave_speed = CFL * dx / (|u| + c_s)
        """
        dx_min = self.dr

        # convert y to primitives
        rho, u, e, p = self.conv_state_to_prim(w)

        # calculate sound speed
        p_safe = np.maximum(p, self.press_floor)
        cs = np.sqrt(self.gamma * p_safe / rho)

        # find the maximum wave speed across the domain
        wave_speed = np.abs(u) + cs
        return cfl * dx_min / wave_speed.max()

    def _apply_bc(self, arr, spec, is_velocity=False):
        """Apply a boundary condition to a primitive ghost array with one ghost
        cell on each side."""
        def lower(spec_i):
            if spec_i == 'reflective':
                arr[0] = -arr[1] if is_velocity else arr[1]
            elif spec_i.startswith('gradient'):
                val = float(spec_i.split(':')[1])
                dx = self.ghost_grid[1] - self.ghost_grid[0]
                arr[0] = arr[1] + val * dx
            elif spec_i == 'extrapolated':
                arr[0] = 2.0 * arr[1] - arr[2]
            elif spec_i.startswith('constant'):
                arr[0] = float(spec_i.split(':')[1])
            else:
                raise Exception(f"Boundary condition '{spec_i}' has not been implemented.")

        def upper(spec_i):
            if spec_i == 'reflective':
                arr[-1] = -arr[-2] if is_velocity else arr[-2]
            elif spec_i.startswith('gradient'):
                val = float(spec_i.split(':')[1])
                dx = self.ghost_grid[-2] - self.ghost_grid[-1]
                arr[-1] = arr[-2] + val * dx
            elif spec_i == 'extrapolated':
                arr[-1] = 2.0 * arr[-2] - arr[-3]
            elif spec_i.startswith('constant'):
                arr[-1] = float(spec_i.split(':')[1])
            else:
                raise Exception(f"Boundary condition '{spec_i}' has not been implemented.")

        lower(spec[0])
        upper(spec[1])

    def __call__(self, t, x):
        """Right-hand side of the semi-discrete finite-volume Euler equations."""
        r = self.grid**self.order
        rho = x[0:self.size] / r
        rho_u = x[self.size:2*self.size] / r
        rho_e = x[2*self.size:] / r

        rho = np.where(rho < self.rho_limit, self.rho_limit, rho)
        u = rho_u / rho
        e = rho_e / rho
        p = rho * (self.gamma - 1.0) * (e - 0.5 * u * u)
        p = np.maximum(p, self.press_floor)

        # Fill primitive ghost arrays and impose boundary conditions
        rho_g = np.empty(self.size + 2)
        u_g   = np.empty(self.size + 2)
        p_g   = np.empty(self.size + 2)
        rho_g[1:-1] = rho
        u_g[1:-1] = u
        p_g[1:-1] = p

        self._apply_bc(rho_g, self._rho_bc, is_velocity=False)
        self._apply_bc(u_g, self._u_bc, is_velocity=True)
        self._apply_bc(p_g, self._e_bc, is_velocity=False)

        # TVD reconstruction in primitive variables
        s_rho = _mc_slope(rho_g)
        s_u   = _mc_slope(u_g)
        s_p   = _mc_slope(p_g)

        rho_l = np.maximum(rho_g[:-1] + 0.5 * s_rho[:-1], self.rho_limit)
        rho_r = np.maximum(rho_g[1:] - 0.5 * s_rho[1:], self.rho_limit)
        u_l = u_g[:-1] + 0.5 * s_u[:-1]
        u_r = u_g[1:] - 0.5 * s_u[1:]
        p_l = np.maximum(p_g[:-1] + 0.5 * s_p[:-1], self.press_floor)
        p_r = np.maximum(p_g[1:] - 0.5 * s_p[1:], self.press_floor)

        f0, f1, f2 = _hllc_flux(rho_l, u_l, p_l, rho_r, u_r, p_r, self.gamma)

        # Geometry factor at cell faces: r^order
        face_r = 0.5 * (self.ghost_grid[:-1] + self.ghost_grid[1:])
        if self.order == 0:
            area = np.ones_like(face_r)
        else:
            area = face_r**self.order

        fw0 = area * f0
        fw1 = area * f1
        fw2 = area * f2

        rhs0 = -(fw0[1:] - fw0[:-1]) / self.dr
        rhs1 = -(fw1[1:] - fw1[:-1]) / self.dr
        rhs2 = -(fw2[1:] - fw2[:-1]) / self.dr

        if self.order != 0:
            rhs1 = rhs1 + self.order * p * self.grid**(self.order - 1)

        return np.concatenate((rhs0, rhs1, rhs2))



if __name__ == '__main__':
    from tqdm import tqdm
    from eulerflow.mathutils import hyperbolic_step
    #%% solving the euler equations for a discrete shock
    order = 2
    ## define grid
    domain_len_m = 10   # size of the domain
    r_min_m = 0.1
    t_max_s = 1.25
    n_grid_pts = 500
    r_grid = np.linspace(r_min_m, domain_len_m, num=n_grid_pts)
    t_grid = np.linspace(0, t_max_s, num=n_grid_pts)

    ## define initial conditions
    p0_pa      = 1
    p_expl_pa   = 100 * p0_pa
    r_expl_m    = 1.5
    rho0_kgpm3 = 1
    
    rho0 = rho0_kgpm3 * np.ones_like(r_grid)
    ## setting the initial conditions using hyperbolic tangent instead of step for stability
    p0   = p_expl_pa * hyperbolic_step(r_grid, r_expl_m, delta=0.1)
    ## setting ambient pressure
    p0[p0 < p0_pa] = p0_pa
    vr0  = np.zeros_like(r_grid)

    ## set up system of equations
    es = EulerSol(r_grid, order=order)
    # create initial conditions
    y0 = es.create_ics(rho0, vr0, p0)

    # array to save whole solution
    rho_all = np.zeros((r_grid.size, t_grid.size))
    u_all = np.zeros_like(rho_all)
    e_all = np.zeros_like(rho_all)
    p_all = np.zeros_like(rho_all)

    # loop through integration and time time steps based on CFL
    t = 0

    with tqdm(total=t_max_s, desc="Solving", unit="t", bar_format="{l_bar}{bar}| {n:.3f}/{total:.2f} [{elapsed}<{remaining}]") as pbar:
        while t < t_max_s:
            # calculate max time step
            dt_max = es.calc_dt(y0)
            t_next = min(t + dt_max, t_max_s)

            # isolating the solution using a mask
            mask = (t_grid > t) & (t_grid < t_next)
            t_sample = t_grid[mask]

            # integrate the system of equations
            res = solve_ivp(es, 
                            [t, t_next], 
                            y0, 
                            max_step=dt_max,
                            #first_step=dt_max,
                            method='RK45',
                            dense_output=True
                            )
            
            if len(t_sample) > 0:
                # extracting primatives
                rho_t, u_t, e_t, p_t = es.conv_to_primitive(res.sol(t_sample))
                
                # adding to big array
                rho_all[:,mask] = rho_t
                u_all[:,mask] = u_t
                e_all[:,mask] = e_t
                p_all[:,mask] = p_t
                
            # save final time and initial conditions for next iteration
            t = res.t[-1]
            y0 = res.y[:,-1]

            # updating the progress bar
            dt_actual = min(dt_max, t_max_s - t)
            pbar.update(dt_actual)
            pbar.set_postfix({"t": f"{t:.2f}", "dt": f"{dt_actual:.2e}"})

    ## density plots
    extent = [t_grid.min(), t_grid.max(), r_grid.min(), r_grid.max()]
    fig, axes = plt.subplots(nrows=2, ncols=2)
    def dens_plot(ax, var, desc, log=False):
        ## create a density plot of a given variable
        if log:
            cset = ax.pcolormesh(t_grid, r_grid, var, norm='log', cmap='jet')
        else:
            cset = ax.pcolormesh(t_grid, r_grid, var, norm='linear', cmap='jet')
        ax.set_title(desc)
        fig.colorbar(cset, ax=ax)
    
    dens_plot(axes[0][0], rho_all, 'density (kg/m^3)')
    dens_plot(axes[0][1], u_all,   'radial velocity (m/s)')
    dens_plot(axes[1][0], e_all,   'total energy (J)')
    dens_plot(axes[1][1], p_all,   'pressure (Pa)')
    axes[1][0].set_xlabel('time (ms)')
    axes[1][1].set_xlabel('time (ms)')
    axes[0][0].set_ylabel('r (m)')
    axes[1][0].set_ylabel('r (m)')

    ## plots at discrete times
    fig, axes = plt.subplots(nrows=2, ncols=2, sharex=True,)
    def lin_plot(ax, var, desc, n_plots=20, log=False):
        ## plot the solution at discrete times
        for it, t_temp in enumerate(t_grid):
            if (it + n_plots) % n_plots == 0:
                t_ms = 1000 * t_temp
                if log:
                    ax.semilogy(r_grid, var[:,it], label=f"t={t_ms:.2f}ms")
                else:
                    ax.plot(r_grid, var[:,it], label=f"t={t_ms:.2f}ms")
        ax.set_ylabel(desc)
        ax.grid(True)

    lin_plot(axes[0][0], rho_all, 'density (kg/m^3)')
    lin_plot(axes[0][1], u_all,   'radial velocity (m/s)')
    lin_plot(axes[1][0], e_all,   'total energy (J)', log=True)
    lin_plot(axes[1][1], p_all,   'pressure (Pa)', log=True)
    axes[1][0].set_xlabel('r (m)')
    axes[1][1].set_xlabel('r (m)')
    axes[1][0].legend()
    #%%
