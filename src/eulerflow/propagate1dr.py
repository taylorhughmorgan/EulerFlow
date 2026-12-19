#!/usr/bin/env python
"""
@author: Hugh Morgan
@date: 2025-04-09
@description: propagate a small particle in a Sedov-Von Neumann-Taylor blast wave.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from eulerflow import TaylorSol


class OdeBase:
    """ Base class for ODE systems for propagators. Assigns particle and flow properties. """
    def __init__(self, 
                 flow_state: TaylorSol,  # flow state 
                 mass_kg: float,       # particle mass
                 a_ref_m2: float,       # particle ballistic reference area
                 cd: float,            # particle drag coefficient
                 vol_m3: float,        # particle volume
                 ):
        self.flow_state = flow_state
        self.mass = mass_kg
        self.a_ref = a_ref_m2
        self.cd = cd
        self.vol  = vol_m3


class DragOde1D(OdeBase):
    """ system of equations for drag-propagating a particle in a given flow 
    state in 1D spherically-symmetric coordinates. """
    def __call__(self, t, y, *args, **kwds):
        """ system of equations: 
            d(x_r)/dt = v_r 
            d(v_r)/dt = F_d / m 
        """
        r, v_r = y
        # calculate the flow state
        rho_flow, _press_flow, vr_flow = self.flow_state.flow_funcs(t, r)
        # calculate the reference velocity, aka diference between particle and flow velocity
        delta_vr = vr_flow - v_r
        # calculate drag force
        f_r = 0.5 * self.cd * rho_flow * self.a_ref * delta_vr * np.abs(delta_vr)
        a_r = f_r / self.mass
        return np.array([v_r, a_r])


class BboOde1D(OdeBase):
    """ System of equations for particle propagations using Basette-Bousinesque-Oseen
        model. """
    def __init__(self, *args, radius_m, **kwargs):
        super().__init__(*args, **kwargs)
        self.radius = radius_m
        self.diam   = 2 * radius_m

    def __call__(self, t, y, *args, **kwds):
        r, v_r = y

        # calculate the flow state
        rho_flow, _press_flow, vr_flow = self.flow_state.flow_funcs(t, r)
        dvr_dt_flow = self.flow_state.dvrdtrt_func(t, r)
        m_fluid = self.vol * rho_flow # displaced fluid mass

        # calculate the reference velocity, aka diference between particle and flow velocity
        delta_vr = vr_flow - v_r
        ## calculate forces
        # drag force
        f_drag = 0.5 * self.cd * rho_flow * self.a_ref * delta_vr * np.abs(delta_vr)

        # Froude–Krylov force due to the pressure gradient in the undisturbed flow
        grad_p = self.flow_state.grad_p_func(t, r)
        f_fk  = -self.vol * grad_p

        # added mass force 
        f_am = 0.5 * m_fluid * dvr_dt_flow

        # Basset force
        f_ba = 0.0

        # summing all forces
        f_net = f_drag + f_fk + f_am + f_ba
        a_r = f_net / (self.mass + 0.5 * m_fluid)

        return np.array([v_r, a_r])
    

class PropagateParticle1D:
    """ Propagate particles in 1D spherical coordinates"""
    def __init__(self, flow_state: TaylorSol):
        self.flow_state = flow_state
        self.__solution_reached = False

    def solve(self, 
              r0: float,        # initial position
              v0: float,        # initial velocity
              t_final: float,    # final time
              part_mass: float, # particle mass
              part_a_ref: float, # particle reference area
              part_cd: float,   # particle drag coefficient
              part_vol: float,  # particle volume
              propagator='drag',# use either 'drag' or 'BBO' for propagator
              ):
        """ Simulate the particle in a given Flow State"""
        # time domain
        t_range = [0, t_final]
        t_sol = np.linspace(t_range[0], t_range[1], num=200)
        r0 = np.array([r0, v0])

        # set up system of equations and solve
        if propagator == 'drag':
            part = DragOde1D(self.flow_state, part_mass, part_a_ref, part_cd, part_vol)
        elif propagator == 'BBO':
            part_radius = (3 * part_vol / (4 * np.pi) ) ** (1.0/3.0)
            part = BboOde1D(self.flow_state, part_mass, part_a_ref, part_cd, part_vol, radius_m=part_radius)
        else:
            raise ValueError(f"propagator='{propagator}' is not recognized. Try 'drag' or 'BBO'. ")
        
        res = solve_ivp(part, t_range, r0, t_eval=t_sol)

        # save the solution
        self.t_sol = res.t
        self.t_ms = 1000 * res.t
        self.r_m  = res.y[0,:]
        self.vr_mps = res.y[1,:]
        
        ## calculating flow velocity
        self.vr_flow_mps = np.zeros_like(self.r_m)
        for i, t in enumerate(self.t_sol):
            self.vr_flow_mps[i] = self.flow_state.vrt_func(t, res.y[0, i])

        self.__solution_reached = True

    def plot_traj(self):
        if not self.__solution_reached:
            raise RuntimeError("Solution has not been reached yet. Run PropagateParticle1D.solve() first")
        ## plotting distance and velocity vs time
        _fig, ax = plt.subplots()
        ax.plot(self.t_ms, self.r_m)
        ax.set_xlabel('time (ms)')
        ax.set_ylabel('displacement (m)')
        ax.grid(True)

        ax2 = ax.twinx()
        ax2.plot(self.t_ms, self.vr_mps, 'r', label='particle vel')
        ax2.plot(self.t_ms, self.vr_flow_mps, 'r--', label='flow vel')
        ax2.set_ylabel('velocity (m/s)')
        ax2.tick_params(axis='y', colors='r')
        ax2.set_ylim([0, 1.1 * self.vr_mps.max()])


if __name__ == '__main__':
    e_blast_j  = 1e10   # blast energy
    r_domain_m = 20     # domain of the problem
    #%% resolving the blast flow field
    ts = TaylorSol(method='TNC')
    ts.solve(e_blast_j, r_domain_m, time_interval='quadratic')
    ts.plot_self_similar()
    ts.disp_fields()
    ts.plot_disc_times()
    ts.plot_scaled_sol()

    #%% simulate the particle propagation in the blast wave
    # assume 1kg cube of cork
    mass_kg    = 1.0       # particle mass
    rho_kgpm3  = 200.0     # particle density
    # calculating volume, radius, ballistic reference area
    vol_m3     = mass_kg / rho_kgpm3
    radius_m   = vol_m3 ** (1./3.)
    a_ref_m2    = radius_m**2
    cd_        = 0.75      # drag coefficient
    r0_m       = 10.0      # initial position
    vr0_mps    = 0.0       # initial velocity

    traj = PropagateParticle1D(ts)
    traj.solve(r0_m, vr0_mps, 2*ts.t_final, mass_kg, a_ref_m2, cd_, vol_m3,
               propagator='BBO')
    traj.plot_traj()

# %%
