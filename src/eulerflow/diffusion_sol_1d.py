#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-09-05
Description: Solve the 1D diffusion equation in cartesian, cylindrical, and spherical coordinates.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from eulerflow.boundary_conditions import generate_bcs_1d


class Diffusion:
    def __init__(self,
                 grid: np.array,                # grid
                 diff_coef: float,               # diffusion coefficient
                 bc_lower: str='constant:2',    # lower boundary condition
                 bc_upper: str='constant:1',    # upper boundary condition
                 order: int=0,                  # order of equations, 0=cartesian, 1=cylindrical/polar, 2=spherical
                 ):
        """ 1D diffusion equation in cartesian coordinates """
        ## setting up the ghost grid
        self.npts = grid.size
        self.grid   = np.copy( grid )
        self.dr     = self.grid[1] - self.grid[0]
        self.ghost_grid       = np.zeros(self.npts + 2)
        self.ghost_grid[1:-1] = self.grid
        self.ghost_grid[0]    = grid[0] - self.dr
        self.ghost_grid[-1]   = grid[-1] + self.dr
        self.u_ghost         = np.zeros(self.npts + 2)
        ## if cylindrical/polar or spherical coordinates are used, ensure that the ghost grid lower bound is greater than zero
        self.order = order
        if (order == 1 or order == 2) and self.ghost_grid[0] <= 0:
            raise ValueError(f"For cylindrical/polar or spherical coordinates, the ghost grid must be > 0. Lower bound={self.ghost_grid[0]}.")
        
        ## second order spatial difference
        self.ds  = (self.ghost_grid[2:] - self.ghost_grid[:-2]) / 2
        self.ds2 = self.ds**2
        
        ## generate boundary conditions
        self.diff_coef = diff_coef
        self.bc_u = generate_bcs_1d(bc_lower, bc_upper)
        
    def create_ics(self, u0: np.array):
        """ Create initial conditions based on initial value """
        return u0 * self.grid ** self.order
    
    def conv_to_primitive(self, u_res: np.array):
        """ Convert result to primative variables """
        u_t = u_res.T / self.grid ** self.order
        return u_t.T
        
    def __call__(self, t: np.array, u: np.array):
        """ Right hand side of the diffusion equation """
        self.u_ghost[1:-1] = u / self.grid ** self.order

        ## apply boundary conditions
        self.bc_u(self.u_ghost, self.ghost_grid)
        
        ## RHS = d^2 (r^alpha * rho) / dr^2 - d (alpha * r^(alpha-1) * rho) / dr
        r_alpha_rho = self.u_ghost * self.ghost_grid ** self.order
        alpha_r_alpha_m1_u = self.order * self.u_ghost * self.ghost_grid ** (self.order - 1)
        term1 = (r_alpha_rho[2:] - 2 * r_alpha_rho[1:-1] + r_alpha_rho[:-2]) / self.ds2
        term2 = (alpha_r_alpha_m1_u[2:] - alpha_r_alpha_m1_u[:-2]) / (2 * self.ds)  # use central differencing
        rhs = term1 - term2
        
        return rhs
    

if __name__ == '__main__':
    #%% set up the grid
    t_grid = np.linspace(0, 2, num=50)
    r_grid  = np.linspace(0.2, 10, num=300)
    ## generate initial conditions
    u0 = np.ones_like(r_grid)
    u0[np.logical_and(r_grid > 3.5, r_grid < 6.5)] = 2

    ## solve the initial value problem
    diffusion = Diffusion(r_grid, 1.0,
                          bc_lower='gradient:0',
                          bc_upper='gradient:0',
                          order=2
                          )
    ics = diffusion.create_ics(u0)
    
    res = solve_ivp(diffusion, [t_grid.min(), t_grid.max()], ics, 
                    method='RK45', t_eval=t_grid)
    
    times = res.t 
    u_t   = diffusion.conv_to_primitive(res.y)
    
    #%% plotting at discrete times
    fig, ax = plt.subplots()
    for it, t_temp in enumerate(times):
        ax.plot(r_grid, u_t[:,it], label=f"time={t_temp:.3f}s")
    ax.grid(True)
    ax.legend()
    
    #%% density plots
    extent = [t_grid.min(), t_grid.max(), r_grid.min(), r_grid.max()]
    fig, ax = plt.subplots()
    
    cset = ax.pcolormesh(t_grid, r_grid, u_t)
    ax.set_title("Temperature vs distance and time")
    fig.colorbar(cset, ax=ax)
    ax.set_ylabel("distance (m)")
    ax.set_xlabel("Time (s)")