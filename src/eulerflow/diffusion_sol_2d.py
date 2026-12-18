#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-09-05
Description: Solve the 1D diffusion equation in cartesian, cylindrical, and spherical coordinates.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp
from eulerflow.boundary_conditions import generate_bcs_1d

class Diffusion:
    def __init__(self,
                 grid: tuple,                   # grid
                 diff_coef: float,               # diffusion coefficient
                 bc_lower: str='constant:2',    # lower boundary condition
                 bc_upper: str='constant:1',    # upper boundary condition
                 order: int=0,                  # order of equations, 0=cartesian, 1=cylindrical/polar, 2=spherical
                 ):
        """ 1D diffusion equation in cartesian coordinates """
        ## setting up the ghost grid
        self.nx, self.ny    = grid[0].size, grid[1].size
        self.shape          = (self.nx, self.ny)
        self.x_grid, self.y_grid      = grid
        self.d_x             = self.x_grid[1] - self.x_grid[0]
        self.d_y             = self.y_grid[1] - self.y_grid[0]
        
        self.ghost_x         = np.zeros(self.nx + 2)
        self.ghost_x[1:-1]   = self.x_grid
        self.ghost_x[0]      = self.x_grid[0] - self.d_x
        self.ghost_x[-1]     = self.x_grid[-1] + self.d_x
        
        self.ghost_y         = np.zeros(self.ny + 2)
        self.ghost_y[1:-1]   = self.y_grid
        self.ghost_y[0]      = self.y_grid[0] - self.d_y
        self.ghost_y[-1]     = self.y_grid[-1] + self.d_y
        self.ghost_mesh_x, self.ghost_mesh_y = np.meshgrid(self.ghost_x, self.ghost_y)
        
        self.u_ghost         = np.zeros((self.nx + 2, self.ny + 2))
        ## if cylindrical/polar or spherical coordinates are used, ensure that the ghost grid lower bound is greater than zero
        self.order = order
        if (order == 1 or order == 2) and self.ghost_x[0] <= 0:
            raise Exception(f"For cylindrical/polar or spherical coordinates, the ghost grid must be > 0. Lower bound={self.ghost_x[0]}.")
        
        ## second order spatial difference
        self.dx  = (self.ghost_x[2:] - self.ghost_x[:-2]) / 2
        self.dx2 = self.dx**2
        self.dy  = (self.ghost_y[2:] - self.ghost_y[:-2]) / 2
        self.dy2 = self.dy**2
        
        ## generate boundary conditions
        self.diff_coef = diff_coef
        #self.bc_u = generate_bcs_1d(bc_lower, bc_upper)
        
    def create_ics(self, u0: np.array):
        """ Create initial conditions based on initial value """
        return u0.reshape(-1)
    
    def conv_to_primitive(self, u_res: np.array):
        """ Convert result to primative variables """
        ntimes = u_res.shape[1]
        u_t = u_res.reshape(self.nx, self.ny, ntimes)
        return u_t
        
    def __call__(self, t: np.array, u_arr: np.array):
        """ Right hand side of the diffusion equation """
        u = u_arr.reshape(self.shape)
        self.u_ghost[1:-1,1:-1] = u / self.x_grid ** self.order

        ## apply boundary conditions
        #self.bc_u(self.u_ghost, self.ghost_grid)
        
        ## RHS = d^2 (r^alpha * rho) / dr^2 - d (alpha * r^(alpha-1) * rho) / dr
        #r_alpha_rho = self.u_ghost * self.ghost_grid ** self.order
        #alpha_r_alpha_m1_u = self.order * self.u_ghost * self.ghost_grid ** (self.order - 1)
        #term1 = (r_alpha_rho[2:] - 2 * r_alpha_rho[1:-1] + r_alpha_rho[:-2]) / self.ds2
        #term2 = (alpha_r_alpha_m1_u[2:] - alpha_r_alpha_m1_u[:-2]) / (2 * self.ds)  # use central differencing
        #rhs = term1 - term2
        d2u_dx2 = (self.u_ghost[2:,1:-1] - 2 * self.u_ghost[1:-1,1:-1] + self.u_ghost[:-2,1:-1]) / self.dx2
        d2u_dy2 = (self.u_ghost[1:-1,2:] - 2 * self.u_ghost[1:-1,1:-1] + self.u_ghost[1:-1,:-2]) / self.dy2
        rhs = self.diff_coef * (d2u_dx2 + d2u_dy2)
        return rhs.reshape(-1)
    

if __name__ == '__main__':
    #%% set up the grid
    ordr  = 0
    t_grid = np.linspace(0, 1, num=50)
    x_grid = np.linspace(0, 10, num=200)
    y_grid = np.linspace(0, 10, num=200)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    nx = len(x_grid)
    ny = len(y_grid)

    u0_arr = np.arange(nx*ny)
    u0_2d  = u0_arr.reshape(nx, ny) / u0_arr.max()

    diff_ex = Diffusion((x_grid, y_grid), 1, order=ordr)
    y0     = diff_ex.create_ics(u0_2d)

    res = solve_ivp(diff_ex, [t_grid.min(), t_grid.max()], y0=y0,
                    t_eval=t_grid )
    
    u_t = diff_ex.conv_to_primitive(res.y)

    fig = plt.figure()
    plt.pcolormesh(x_mesh, y_mesh, u_t[:, :, 0])
    plt.title(f"Diffusion at t={t_grid.min():.2f}s")
    
    fig = plt.figure()
    plt.pcolormesh(x_mesh, y_mesh, u_t[:, :, -1])
    plt.title(f"Diffusion at t={t_grid.max():.2f}s")
    #%%
    fig, ax = plt.subplots()
    cax = ax.pcolormesh(x_mesh, y_mesh, u_t[:, :, 0])
    fig.colorbar(cax)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    def animate(frame):
        cax.set_array(u_t[:,:,frame].flatten())

    ani = FuncAnimation(fig, animate, frames=len(t_grid))
    ani.save("DiffusionExample.mp4")
    plt.show()