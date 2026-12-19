#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-08-26
Description: Solve the 1D Euler equations in cartesian, cylindrical, and polar coordinates using the Jameson-Shmidt Turkel numerical scheme in 1D.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from eulerflow.boundary_conditions import generate_bcs_1d
from eulerflow.jameson_schmidt_turkel import jst_2nd_order_euler_flux, jst_dissip_flux


class EulerSolQuasi1D:
    def __init__(self,
                 grid: np.array,                # computational grid
                 s_x: np.array,                 # area ratio as a function of axial distance
                 alpha: list | None=None,        # dissipative flux terms for spatial differencing
                 beta: list | None=None,        # dissipative flux terms for spatial differencing
                 gamma: float=1.4,              # ratio of specific heats
                 r_spec_jpkgk: float=287.05287, # Ideal gas constant, J/kg-K
                 bcs: dict | None=None
                 ):
        """
        Solve Euler's system of equations describing the behavior of inviscid, compressible flow by reducing to a system of ordinary differential equations.
        """
        if bcs is None:
            bcs = {'u': ['gradient:0', 'gradient:0'], 'p': ['reflective', 'gradient:0'], 't': ['gradient:0', 'gradient:0']}
        if beta is None:
            beta = [0.25, 0.5]
        if alpha is None:
            alpha = [0.5, 0.5]
        self.grid = grid
        self.s_x  = s_x
        self.r_x  = np.sqrt(s_x)
        self.size = grid.size
        self.gamma = gamma
        ## ideal gas constant
        self.r_spec_jpkgk = r_spec_jpkgk

        ## spatial differencing and numerical diffusion coefficients
        self.alpha = alpha
        self.beta  = beta

        ## setting up ghost grid
        self.dr              = grid[1] - grid[0]
        self.ghost_grid       = np.zeros(self.grid.size + 2)
        self.ghost_grid[1:-1] = self.grid
        self.ghost_grid[0]    = grid[0] - self.dr
        self.ghost_grid[-1]   = grid[-1] + self.dr

        self.ghost_rho = np.ones_like(self.ghost_grid)
        self.ghost_u   = np.zeros_like(self.ghost_grid)
        self.ghost_e   = np.zeros_like(self.ghost_grid)
        self.ghost_p   = np.ones_like(self.ghost_grid)
        self.ghost_t   = np.zeros_like(self.ghost_grid)

        ## cross-sectional area and it's dervivateive as a function of axial distance, ghost grid
        self.ghost_s_x   = np.interp(self.ghost_grid, self.grid, self.s_x)
        ## use central differencing to determing the derivative
        self.ds_dx_x     = (self.s_x[2:] - self.s_x[:-2]) / (self.grid[2:] - self.grid[:-2])
        self.ghost_ds_dx  = np.interp(self.ghost_grid, self.grid[1:-1], self.ds_dx_x)

        ## defining boundary conditions
        self.__u_bc = generate_bcs_1d(bcs['u'][0], bcs['u'][1])
        self.__p_bc = generate_bcs_1d(bcs['p'][0], bcs['p'][1])
        self.__t_bc = generate_bcs_1d(bcs['t'][0], bcs['t'][1])


    def create_ics(self, 
                  rho0: np.array, 
                  v0: np.array, 
                  p0: np.array):
        """ Convert primative variables into initial conditions - W0 """
        ## using equations of state, calculate internal energy
        e0 = p0 / (rho0 * (self.gamma - 1)) + 0.5 * v0**2
        w0 = [rho0 * self.s_x,
              rho0 * v0 * self.s_x,
              rho0 * e0 * self.s_x]
        return np.concatenate(w0)
    

    def conv_to_primitive(self, w: np.array):
        """ Convert W result to primative values """
        rho   = w[0:self.size,:].T / self.s_x             # first block contains rho
        rho_u = w[self.size:2*self.size,:].T / self.s_x   # second block contains rho*U
        rho_e = w[2*self.size:,:].T / self.s_x            # third block contains rho*E

        rho = rho.T
        u = rho_u.T / rho
        e = rho_e.T / rho
        p = rho * (self.gamma - 1) * (e - 0.5 * u**2)
        return rho, u, e, p
    
    def __call__(self, t, x):
        """
        For the flow in a 1D channel with a given slowly-varying cross-sectional area S(x), we can write the Euler equations as
            d[W*S(x)] / dt + d[F*S(x)] / dx = Q
        where
                [  rho  ]       [   rho*u   ]       [    0    ]
            W = [ rho*u ]   F = [ rho*u*u+p ]   Q = [ p*S'(x) ]
                [ rho*E ]       [  rho*u*H  ]       [    0    ]
        p, rho, u, E and H denote the pressure, density, velocity , total energy and total enthalpy. For a
perfect gas
            E = p / (rho*(gamma-1)) + 1/2 * u^2
            H = E + p / rho
        where gamma is the ratio of specific heats.
        """
        rho   = x[0:self.size] / self.s_x             # first block contains rho
        rho_u = x[self.size:2*self.size] / self.s_x   # second block contains rho*U
        rho_e = x[2*self.size:] / self.s_x            # third block contains rho*E

        ## convert to primatives - Apply equations of staate
        u = rho_u / rho
        e = rho_e / rho
        p = rho * (self.gamma - 1) * (e - 0.5 * u**2)
        #h = e + p / rho
        t_temp = p / (rho * self.r_spec_jpkgk)

        ## ALL FOLLOWING SCALAR VALUES LIE ALONG THE GHOST GRID
        ## apply boundary conditions to u, p and t
        self.ghost_u[1:-1] = u
        self.ghost_p[1:-1] = p
        self.ghost_t[1:-1] = t_temp
        self.__u_bc(self.ghost_u, self.ghost_grid)
        self.__p_bc(self.ghost_p, self.ghost_grid)
        self.__t_bc(self.ghost_t, self.ghost_grid)

        ## apply equations of state to calculate rho, U, and E on the ghost grid
        self.ghost_rho = self.ghost_p / (self.ghost_t * self.r_spec_jpkgk)
        self.ghost_e   = self.ghost_p / (self.ghost_rho * (self.gamma - 1)) + 0.5 * self.ghost_u**2
        h = self.ghost_e + self.ghost_p / self.ghost_rho
        cs = np.sqrt( self.gamma * self.ghost_p / self.ghost_rho)

        ## develop W - state vector variable
        w = [self.ghost_rho * self.ghost_s_x,
             self.ghost_rho * self.ghost_u * self.ghost_s_x,
             self.ghost_rho * self.ghost_e * self.ghost_s_x
             ]
        
        ## develop F - flux vector variable
        f = [self.ghost_rho * self.ghost_u * self.ghost_s_x,
             (self.ghost_rho * self.ghost_u**2 + self.ghost_p) * self.ghost_s_x,
             self.ghost_rho * self.ghost_u * h * self.ghost_s_x
             ]

        ## develop S - source term variable
        s_source = [np.zeros_like(self.ghost_p), 
                    self.ghost_p * self.ghost_ds_dx,
                    np.zeros_like(self.ghost_p) ]
        
        ## calculate second-order Euler flux and dissipation flux
        q_j = jst_2nd_order_euler_flux(f)
        d_j = jst_dissip_flux(w, self.ghost_p, self.ghost_u, cs, self.alpha, self.beta)
        
        r_j = []
        for s_temp, q_temp, d_temp in zip(s_source, q_j, d_j):
            r_j.append( s_temp[1:-1] -1 / self.dr * (q_temp - d_temp) )
        
        return np.concatenate(r_j)


class Rocket1D:
    def __init__(self,
                 grid_m: np.array,          # 1D axial grid, meters
                 s_x_m2: np.array,          # area as a function of axial distance, m^2
                 rho0_kgpm3: np.array,     # ambient air density, kg/m^3
                 p0_pa: np.array,          # initial pressure
                 v0_mps: np.array,          # ambient air density, m/s
                 times_s: float,            # solution times, seconds
                 scale_len_m: float=1,      # length scale, meters
                 scale_temp_k: float=300,   # scale temperature, Kelvin
                 gamma: float=1.4,          # ratio of specific heats, N/A
                 r_spec_jpkgk: float=287.05287, # Ideal gas constant, J/kg-K
                 ):
        """
        Convert the parameters to nondimensional form, for speed and numerical stability.
        """
        self.gamma      = gamma
        self.n_grid_pts   = grid_m.size

        ## dimensionless parameters: scale using rhoScale, PScale, and scale_len_m
        self.scale_len_m        = scale_len_m
        self.p_scale_pa         = p0_pa.min()
        self.rho_scale_kgpm3    = rho0_kgpm3.min()
        self.u_scale             = np.sqrt(self.p_scale_pa / self.rho_scale_kgpm3)

        self.grid   = grid_m / scale_len_m
        self.times  = times_s / scale_len_m * self.u_scale
        self.s_x_star = s_x_m2 / scale_len_m**2
        ## NEED TO SCALE IDEAL GAS CONSTANT
        self.r_spec_star = r_spec_jpkgk / self.u_scale**2 * scale_temp_k

        ## setting the initial conditions
        self.rho0 = rho0_kgpm3 / self.rho_scale_kgpm3
        self.p0   = p0_pa / self.p_scale_pa
        self.v0   = v0_mps / self.u_scale

        ## time and grid in dimensional/metric scale
        self.r_m = self.grid * scale_len_m
        self.t_s = self.times * scale_len_m / self.u_scale
        self.t_mesh_s, self.r_mesh_m = np.meshgrid(self.t_s, self.r_m)
    
    def solve(self,
              boundary_conditions: dict,
              method: str='RK45'):
        """ Solve the system of partial differential equations using scipy.integrate.solve_ivp"""
        self.odes = EulerSolQuasi1D(self.grid, self.s_x_star, gamma=self.gamma,
                                    bcs=boundary_conditions, r_spec_jpkgk=self.r_spec_star)
        self.y0 = self.odes.create_ics(self.rho0, self.v0, self.p0)
        t_range = [self.times.min(), self.times.max()]
        r_range = [self.grid.min(), self.grid.max()]
        
        print(f"Solving the Euler Equation as a system of ODES. \nt_range={t_range}(dimensionless) \nnGridPts={self.n_grid_pts}\nr_range={r_range}(dimensionless)")
        res = solve_ivp(self.odes, t_range, self.y0,
                        t_eval=self.times,
                        method=method)
        
        rho_star_t, u_star_t, _e_star_t, p_star_t = self.odes.conv_to_primitive(res.y)
        self.rho = rho_star_t * self.rho_scale_kgpm3
        self.u   = u_star_t * np.sqrt(self.p_scale_pa / self.rho_scale_kgpm3)
        self.p   = p_star_t * self.p_scale_pa
        self.e   = self.p / (self.rho * (self.gamma - 1)) + 0.5 * self.u**2
        return res

    def plot_area_relation(self):
        """ Plot the radius, area, and area derivative with respect to axial distance """
        _fig, ax = plt.subplots()
        color = 'tab:blue'
        ax.plot(self.odes.grid, self.odes.r_x, label='Area', color=color)
        ax.set_ylim(0, self.odes.r_x.max())
        ax.grid(True)
        ax.set_xlabel('distance (m)')
        ax.set_ylabel('radius(m)', color=color)
        ax.tick_params(axis='y', labelcolor=color)

        color = 'tab:red'
        ax2 = ax.twinx()
        ax2.plot(self.odes.ghost_grid, self.odes.ghost_s_x, label='dArea/dx', color=color)
        ax2.set_ylabel('dArea/dx (m)', color=color)
        ax2.tick_params(axis='y', labelcolor=color)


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
            for it, t_temp in enumerate(self.times):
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
    ## final time
    times = np.linspace(0, 0.002, num=100)
    ## setting up the grid
    x = np.linspace(0,10, num=300)
    ## area vs radial distance
    area_x = np.ones_like(x)
    area_x[x < 5]  = 1 + 1.5 * (1 - x[x<5]/5)**2
    area_x[x >= 5] = 1 + 0.5 * (1 - x[x>=5]/5)**2

    ## setting initial conditions
    p0   = 101325 * np.ones_like(x)
    u0   = 83 * np.ones_like(x)
    rho0 = 1.225 * np.ones_like(x)
    p0[x < 2] = 4 * 101325
    ## boundary conditions
    bcs = {'u' : ['gradient:0', 'extrapolated'], #['constant:0.28859435', 'extrapolated'],
           'p' : ['gradient:0', 'gradient:0'], #['constant:10', 'constant:4'],
           't' : ['gradient:0', 'extrapolated'] #['constant:0.96505', 'extrapolated']
           }
    
    #%% setting up the Rocket problem
    engine = Rocket1D(x, area_x, rho0, p0, u0, times)

    res = engine.solve(bcs)
    engine.plot_area_relation()
    engine.disp_fields()
    engine.plot_disc_times()