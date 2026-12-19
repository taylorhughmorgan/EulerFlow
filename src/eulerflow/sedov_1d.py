#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-08-26
Description: Solve the 1D Euler equations in cartesian, cylindrical, and spherical coordinates using a MUSCL-HLLC finite-volume scheme in 1D.
"""
from __future__ import annotations

import time
from math import gamma as gamma_func

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from eulerflow.euler_sol_1d import EulerSol, ShockReachEnd
from eulerflow.mathutils import hyperbolic_step


class SedovBlast:
    def __init__(self,
                 scale_len_m: float,        # length scale
                 domain_len_m: float,       # size of the domain
                 r_expl_m: float,           # radius of explosion
                 p_expl_pa: float,          # pressure of explosion
                 t_final_s: float,          # final simulation time
                 rho0_kgpm3: float=1.225,  # ambient air density, kg/m^3
                 p0_pa: float=101325,      # ambient air pressure, Pa
                 order: int=0,              # order of the equations, 0=cartesian, 1-cylindrical, 2=spherical
                 gamma: float=1.4,          # ratio of specific heats, N/A
                 min_n_grid_pts: int=500,      # minimum number of grid points
                 relax_factor: float=0.15,   # step function relaxation factor, improves numerical stability
                 bcs: dict | None=None,            # boundary conditions; defaults to symmetry at origin
                 ):
        """
        Convert the parameters of the Sedov blast to nondimensional form, for speed and numerical stability.
        """
        self.scale_len_m    = scale_len_m
        self.domain_len_m   = domain_len_m
        self.r_expl_m       = r_expl_m
        self.p_expl_pa      = p_expl_pa
        self.p0_pa         = p0_pa
        self.rho0_kgpm3    = rho0_kgpm3
        self.order          = order
        self.gamma          = gamma
        if bcs is None:
            # Symmetry at the origin: scalar quantities are even (zero gradient)
            # and radial velocity is odd (reflective), with a transmissive outer
            # boundary.
            bcs = {'rho': ['reflective', 'gradient:0'],
                   'u':   ['reflective', 'gradient:0'],
                   'e':   ['reflective', 'gradient:0']}
        self.bcs = bcs

        ## dimensionless parameters: scale using rho0, P0, and length scale
        u_scale  = np.sqrt(p0_pa / rho0_kgpm3)
        len_star = domain_len_m / scale_len_m
        r_exp_star = r_expl_m / scale_len_m
        p_exp_star = p_expl_pa / p0_pa
        t_fin_star = t_final_s * u_scale / scale_len_m

        ## set up the radial grid, we want at least 10 points for the explosion
        n_grid_pts = len_star / r_exp_star * 10
        self.n_grid_pts = int( np.ceil( max(min_n_grid_pts, n_grid_pts) ) )

        r_min_star = min(r_exp_star / 10, len_star / 100)
        self.grid = np.linspace(r_min_star, len_star, num=self.n_grid_pts)
        self.t_star = np.linspace(0, t_fin_star, num=min_n_grid_pts)

        self.dr = self.grid[1] - self.grid[0]

        ## setting the initial conditions
        self.rho0 = np.ones_like(self.grid)
        #self.p0   = np.ones_like(self.grid)
        self.v0   = np.zeros_like(self.grid)
        ## use hyperbolic tangent instead of step function for numerical stability
        self.p0   = p_exp_star * hyperbolic_step(self.grid, r_exp_star, delta=relax_factor)
        self.p0[self.p0 < 1] = 1.0

        ## calculate the internal energy of the explosion (excess over ambient)
        ## n is the spatial dimension (order+1) and omega_n is the surface area
        ## of the unit n-sphere.
        n = order + 1
        self.v_expl_m3 = np.pi ** (n/2) / gamma_func(n/2 + 1) * r_expl_m**n
        omega_n = 2.0 * np.pi**(n / 2.0) / gamma_func(n / 2.0)
        rstar = self.grid
        excess = (self.p0 - 1.0) / (self.gamma - 1.0)
        integrand = excess * omega_n * rstar**(n - 1)
        energy_star = np.trapezoid(integrand, x=rstar)
        if rstar[0] > 0.0:
            energy_star += excess[0] * omega_n * rstar[0]**n / n
        self.e_expl_j = p0_pa * scale_len_m**n * energy_star

        ## time and grid in dimensional/metric scale
        self.r_m = self.grid * scale_len_m
        self.u_scale = u_scale
    

    def solve(self,
              method: str='RK45',
              terminate: bool=False,    # terminate prematurely if the shock front reaches the end of the domain
              ):
        """ Solve the system of partial differential equations using scipy.integrate.solve_ivp"""
        odes = EulerSol(self.grid, order=self.order, gamma=self.gamma,
                        alpha=[0.5, 0.5], beta=[0.25, 0.5], bcs=self.bcs)
        y0 = odes.create_ics(self.rho0, self.v0, self.p0)
        t_range = [self.t_star.min(), self.t_star.max()]
        r_range = [self.grid.min(), self.grid.max()]
        
        ## set stopping criteria
        stop_criteria = ShockReachEnd(self.grid, self.order, self.gamma, terminate)
        print(f"Solving the Euler Equation as a system of ODES. \nt_range={t_range}(dimensionless) \nnGridPts={self.n_grid_pts}\nr_range={r_range}(dimensionless)")
        ## timing the execution
        start_time = time.perf_counter()
        res = solve_ivp(odes, t_range, y0,
                        t_eval=self.t_star,
                        method=method,
                        events=stop_criteria)

        ## reporting the run time
        execution_time = time.perf_counter() - start_time
        print(f"Run completed! Execution time = {1000*execution_time:.3f}ms")
        
        ## creating a time array based on result times (possible conflict with self.times as it can about prematurely)
        self.res = res
        self.t_s = self.scale_len_m / self.u_scale * res.t
        self.t_mesh_s, self.r_mesh_m = np.meshgrid(self.t_s, self.r_m)

        ## converting results.y into primatives then converting to SI values
        rho_star_t, u_star_t, _e_star_t, p_star_t = odes.conv_to_primitive(res.y)
        self.rho = rho_star_t * self.rho0_kgpm3
        self.u   = u_star_t * np.sqrt(self.p0_pa / self.rho0_kgpm3)
        self.p   = p_star_t * self.p0_pa
        self.e   = self.p / (self.rho * (self.gamma - 1)) + 0.5 * self.u**2


    def disp_fields(self):
        """ Display the field variables as functions of space and time """
        fig, axes = plt.subplots(nrows=2, ncols=2)
        def field(ax, val, desc, log_plot=False):
            if log_plot: norm='log'
            else: norm='linear'
            cs = ax.pcolormesh(1000*self.t_mesh_s, self.r_mesh_m, val,
                           norm=norm, cmap='jet')
            fig.colorbar(cs, ax=ax, label=desc)

        field(axes[0][0], self.rho, r"density ($kg/m^3$)")
        field(axes[1][0], self.u,   r"velocity ($m/s$)")
        field(axes[0][1], self.p,   r"Pressure ($Pa$)", log_plot=True)
        field(axes[1][1], self.e,   r"Total Energy ($J$)", log_plot=True)
        axes[1][0].set_xlabel('time (ms)')
        axes[1][1].set_xlabel('time (ms)')
        axes[0][0].set_ylabel('distance (m)')
        axes[1][0].set_ylabel('distance (m)')


    def plot_disc_times(self, n_plots=20):
        """ plots at discrete times """
        _fig, axes = plt.subplots(nrows=2, ncols=2, sharex=True,)
        def lin_plot(ax, var, desc, log=False):
            ## plot the solution at discrete times
            for it, t_temp in enumerate(self.t_s):
                if (it + n_plots) % n_plots == 0:
                    t_ms = 1000 * t_temp
                    if log:
                        ax.semilogy(self.r_m, var[:,it], label=f"t={t_ms:.2f}ms")
                    else:
                        ax.plot(self.r_m, var[:,it], label=f"t={t_ms:.2f}ms")
            ax.set_ylabel(desc)
            ax.grid(True)

        lin_plot(axes[0][0], self.rho, 'density (kg/m^3)')
        lin_plot(axes[1][0], self.u,   'velocity (m/s)')
        lin_plot(axes[0][1], self.p,   'pressure (Pa)', log=True)
        lin_plot(axes[1][1], self.e,   'total energy (J)', log=True)
        axes[1][0].set_xlabel('r (m)')
        axes[1][1].set_xlabel('r (m)')
        axes[1][0].legend()


if __name__ == '__main__':
    #%%
    # Strong-shock validation case (kept well inside the strong-shock regime)
    len_scale_m = 1.0       # length scale of the problem
    domain_len_m = 1.5      # size of the domain
    p_amb_pa = 101325.0     # ambient air pressure
    p_expl_pa = 20000.0 * p_amb_pa  # Explosive pressure
    r_expl_m = 0.2          # radius of explosion
    t_fin_s  = 7.835e-5     # final simulation time (shock at r ~ 1 m)
    rho_amb_kgpm3 = 1.225   # ambient air density
    order = 2               # order of solution

    blast = SedovBlast(len_scale_m, domain_len_m, r_expl_m, p_expl_pa, t_fin_s,
                       p0_pa=p_amb_pa, rho0_kgpm3=rho_amb_kgpm3, order=order,
                       relax_factor=0.015, min_n_grid_pts=400)
    blast.solve(terminate=False)
    blast.disp_fields()
    blast.plot_disc_times()

    #%% compare to analytical solution at the final simulation time
    from eulerflow.taylor_neumann_sedov import TaylorSol
    ts = TaylorSol(rho0_kgpm3=rho_amb_kgpm3, press0_pa=p_amb_pa, npts=1000)
    ts.solve(blast.e_expl_j, domain_len_m)
    t_final = blast.t_s[-1]
    r_analytic = ts.r_t(t_final)
    analytic = np.array([ts.flow_funcs(t_final, ri) for ri in blast.r_m])
    rho_ana, p_ana, u_ana = analytic[:, 0], analytic[:, 1], analytic[:, 2]

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(12, 4))
    axes[0].plot(blast.r_m, blast.rho[:, -1], label='numerical')
    axes[0].plot(blast.r_m, rho_ana, 'r--', label='analytical')
    axes[0].set_ylabel('density (kg/m^3)')
    axes[1].plot(blast.r_m, blast.u[:, -1], label='numerical')
    axes[1].plot(blast.r_m, u_ana, 'r--', label='analytical')
    axes[1].set_ylabel('velocity (m/s)')
    axes[2].semilogy(blast.r_m, blast.p[:, -1], label='numerical')
    axes[2].semilogy(blast.r_m, p_ana, 'r--', label='analytical')
    axes[2].set_ylabel('pressure (Pa)')
    for ax in axes:
        ax.set_xlabel('radial coordinate (m)')
        ax.grid(True)
        ax.legend()
    for ax in axes:
        ax.axvline(r_analytic, color='k', linestyle=':', alpha=0.5)
