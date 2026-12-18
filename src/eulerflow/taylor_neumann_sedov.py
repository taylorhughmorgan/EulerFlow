#!/usr/bin/env python
"""
@author: Hugh Morgan
@date: 2024-08-26
@description: Solve the Taylor-Von Neumann-Sedov analytical solution to the Euler Equations using the self-similarity variable approach.
"""
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time


def p_ratio_fit(x, a, b, c):
    return a + b * x ** c


class SelfSimilarSol:
    """ Right hand side (RHS) of self-similar solution to the Sedov Von-Nuemann Taylor solution to the Euler eqns"""
    def __init__(self, gamma, xi):
        self.gamma = gamma
        self.xi = xi
        ## gamma-dependent coefficients to the sedov problem
        self.nu = np.zeros(5)
        self.nu[0] = -(13 * gamma**2 - 7 * gamma + 12) / ((3*gamma - 1) * (2*gamma + 1))
        self.nu[1] = 5 * (gamma - 1) / (2*gamma + 1)
        self.nu[2] = 3.0 / (2*gamma + 1)
        self.nu[3] = -self.nu[0] / (2 - gamma)
        self.nu[4] = -2.0 / (2 - gamma)
    
    def z_rhs(self, v):
        # right hand side of Z (function of V)
        return (self.gamma * (self.gamma - 1) * (1 - v) * v**2) / (2 * (self.gamma * v - 1))
    
    def g_rhs(self, v):
        # right hand side of G (function of V)
        term1 = (self.gamma + 1) / (7 - self.gamma) * (5 - (3 * self.gamma - 1) * v)
        term2 = (self.gamma + 1) / (self.gamma - 1) * (self.gamma * v - 1)
        return (self.gamma + 1) / (self.gamma - 1) * term2**self.nu[2] * \
            term1**self.nu[3] * ((self.gamma + 1) / (self.gamma - 1) * (1 - v))**self.nu[4]

    def v_rhs(self, v):
        # right hand side of xi-V equation (xi as a function of V)
        term1 = (self.gamma + 1) / (7 - self.gamma) * (5 - (3*self.gamma - 1) * v)
        term2 = (self.gamma + 1) / (self.gamma - 1) * (self.gamma * v - 1)
        return (0.5 * (self.gamma + 1) * v)**-2 * term1**self.nu[0] * term2**self.nu[1]

    def residual(self, x):
        # calculate the residuals by taking the difference between X, V, and G and their RHS
        z, v, g = x
        return np.array([z - self.z_rhs(v), self.xi - self.v_rhs(v)**(1./5.), g - self.g_rhs(v)])
    
    def __call__(self, v):
        # objective function for calling minimization
        return np.abs( self.xi - self.v_rhs(v)**(1./5.) )


class TaylorSol:
    def __init__(self, 
                 rho0_kgpm3: float=1.225,  # ambient air density, kg/m^3
                 press0_pa: float=101325,  # ambient air pressure, Pa
                 npts: int=500,             # number of spatial points to solve for
                 gamma: float=1.4,          # ratio of specific heats
                 mu_pas: float=1.789e-5,   # dynamic viscosity, Pascal-seconds
                 method: str='TNC',         # solution method used (kept for API compatibility)
                 ):
        """ Sedov solution """
        self.npts = npts
        self.gamma = gamma
        self.rho0_kgpm3 = rho0_kgpm3
        self.press0_pa  = press0_pa
        self.mu_pas     = mu_pas
        if gamma <= 1.0 or gamma >= 2.0:
            raise ValueError("gamma must satisfy 1 < gamma < 2 for the Sedov solution.")

        self.simfunc = SelfSimilarSol(gamma, 1.0)
        nu = self.simfunc.nu
        g = self.gamma
        log_term2_const = np.log((g + 1.0) / (g - 1.0))
        # w = ln(gamma*V - 1); at the shock V = 2/(gamma+1)
        w_shock = np.log((g - 1.0) / (g + 1.0))

        def state_from_w(w):
            """Evaluate the self-similar solution as a function of w=ln(gamma*V-1).

            Parameterizing by w avoids catastrophic cancellation in gamma*V-1
            near the centre of the blast (xi -> 0), where V -> 1/gamma.
            """
            w = np.asarray(w, dtype=float)
            ew = np.exp(w)
            v = (1.0 + ew) / g
            term1 = (g + 1.0) / (7.0 - g) * (5.0 - (3.0 * g - 1.0) * v)
            log_term1 = np.log(term1)
            log_term2 = w + log_term2_const
            log_xi = 0.2 * (-2.0 * np.log(0.5 * (g + 1.0) * v)
                            + nu[0] * log_term1 + nu[1] * log_term2)
            log_pref = np.log((g + 1.0) / (g - 1.0))
            log_g = log_pref + nu[2] * log_term2 + nu[3] * log_term1 + \
                nu[4] * np.log((g + 1.0) / (g - 1.0) * (1.0 - v))
            log_z = np.log(g * (g - 1.0)) + np.log(1.0 - v) + 2.0 * np.log(v) - \
                np.log(2.0) - w
            return log_xi, v, log_g, log_z

        ## looping through xi and solving the system of equations
        self.xi_arr = np.linspace(1e-10, 1, num=npts)[::-1]
        log_xi_target = np.log(self.xi_arr)

        ## Solve log(xi)(w) = log(xi_target) by vectorized bisection.
        ## xi(w) is monotonic in w on (-inf, w_shock].
        w_lo = w_shock - (np.abs(log_xi_target.min()) + 5.0) / (nu[1] / 5.0)
        w_lo = np.full_like(log_xi_target, w_lo)
        w_hi = np.full_like(log_xi_target, w_shock)
        # ensure bracket
        def log_xi_of(w_vec):
            return state_from_w(w_vec)[0]
        while np.any(log_xi_of(w_lo) > log_xi_target):
            w_lo = w_lo - np.maximum(1.0, np.abs(w_lo) * 0.5)
        for _ in range(200):
            w_mid = 0.5 * (w_lo + w_hi)
            lx = log_xi_of(w_mid)
            swap = lx < log_xi_target
            w_lo = np.where(swap, w_mid, w_lo)
            w_hi = np.where(swap, w_hi, w_mid)
        self._w = 0.5 * (w_lo + w_hi)

        log_xi_calc, self.v_profile, self._log_g, self._log_z = state_from_w(self._w)
        # Z can be enormous near xi=0 (temperature diverges); keep it finite.
        self.g_profile = np.exp(self._log_g)
        self.z_profile = np.exp(np.clip(self._log_z, -700.0, 700.0))

        self.sols = np.column_stack((self.z_profile, self.v_profile, self.g_profile))
        self.residuals = np.zeros_like(self.sols)
        self.residuals[:, 1] = log_xi_calc - log_xi_target
        self.totreserror = np.linalg.norm(self.residuals, axis=1)
        self.toterror = np.sum(self.totreserror)

        ## Normalized self-similar profiles.  These are normalized by the
        ## immediate post-shock (strong-shock) values, so they range from 0 to 1.
        log_fac = np.log((self.gamma + 1.0) / (self.gamma - 1.0))
        self.rho_over_rho1 = self.g_profile * (self.gamma - 1) / (self.gamma + 1)
        self.v_over_v1 = self.xi_arr * self.v_profile * (self.gamma + 1) / 2
        log_p_ratio = self._log_g + self._log_z + 2.0 * np.log(self.xi_arr) + \
            np.log((self.gamma + 1.0) / (2.0 * self.gamma))
        self.p_over_p1 = np.exp(log_p_ratio)
        log_t_ratio = self._log_z + 2.0 * np.log(self.xi_arr) + \
            np.log((self.gamma + 1.0)**2 / (2.0 * self.gamma * (self.gamma - 1.0)))
        self.t_over_t1 = np.exp(np.clip(log_t_ratio, -700.0, 700.0))
        self.p_ratio_fit = self.p_over_p1

        ## calculating beta value, should be around 1.033 for gamma=1.4
        # Energy integral: E = 16*pi*beta^5/25 * integral(...)
        xi_asc = self.xi_arr[::-1]
        v_asc = self.v_profile[::-1]
        log_g_asc = self._log_g[::-1]
        log_z_asc = self._log_z[::-1]
        lnxi_asc = np.log(xi_asc)
        kinetic = np.exp(log_g_asc + 4.0 * lnxi_asc) * 0.5 * v_asc**2
        internal = np.exp(log_g_asc + log_z_asc + 4.0 * lnxi_asc) / \
            (self.gamma * (self.gamma - 1.0))
        integrand = kinetic + internal
        rhs = np.trapezoid(integrand, x=xi_asc)
        self.beta = (25.0 / (16.0 * np.pi * rhs))**(1.0 / 5.0)

        # reversing xi and V for readability / gradient interpolation
        xi_rev = self.xi_arr[::-1]
        v_rev = self.v_profile[::-1]
        # calculating the gradient and laplacian
        self.__v_grad   = (v_rev[1:] - v_rev[:-1]) / (xi_rev[1:] - xi_rev[:-1])
        self.__xi_mid  = (xi_rev[1:] + xi_rev[:-1]) / 2
        self.__v_grad2  = (v_rev[2:] - 2 * v_rev[1:-1] + v_rev[:-2]) / (xi_rev[2:] - xi_rev[:-2])**2
        self.__xi_mid2 = (xi_rev[2:] + xi_rev[:-2]) / 2

        print(f"For gamma={gamma:.1f}, beta={self.beta:.4f}, total error={self.toterror:.2e}")

    def solve(self,
              e_blast: float,             # blast energy released, joules
              r_domain: float,            # maximum radius of the domain, meters
              time_interval: str='quadratic',# time scaling of the problem, either 'linear' or 'quadratic'
              t_start: float=0.0,         # start time in seconds
              debug: bool=False,         # print out debug statement
              ):
        """ calculate parameters for a given explosion """
        self.e_blast_j   = e_blast

        ## calculating the time it takes for the shock to reach the end of the domain
        self.t_final = np.sqrt( self.rho0_kgpm3 / e_blast * (r_domain / self.beta)**5 )
        
        # calculate the breakdown time - time at which these equations become no longer valid
        self.p_breakdown = (self.gamma + 1) / (self.gamma - 1) * self.press0_pa
        self.t_breakdown = 4 * np.sqrt(2 * self.rho0_kgpm3) * (5 * self.e_blast_j * self.beta**5)**(1./3.) / (25 * self.press0_pa**(5./6.)) * ( (self.gamma - 1) / (self.gamma + 1)**2 )**(5./6.)
        self.r_breakdown = self.r_t(self.t_breakdown)
        
        if debug:
            e_blast_mj = self.e_blast_j / 1e6
            print(f"For E_blast={e_blast_mj:.2f}MJ, R_domain={r_domain:.2f}m, shock arrival time={1000*self.t_final:.2f}ms")
            print(f"P_breakdown={self.p_breakdown/1e6:.2f}MPa, t_breakdown= {1000*self.t_breakdown:.2f}ms, R_breakdown={self.r_breakdown:.2f}m")

        ## setting up spatial and temporal grid
        if time_interval == 'linear':
            self.t_grid = np.linspace(t_start, self.t_final, num=self.npts)
        elif time_interval == 'quadratic':
            self.t_grid = np.linspace(np.sqrt(t_start), np.sqrt(self.t_final), num=self.npts)**2
            # sometimes the final value in t_grid is greater than the final time
            self.t_grid[self.t_grid > self.t_final] = self.t_final
        else:
            raise Exception(f"'{time_interval}' is not an acceptable argument for time scaling.")
        
        self.r_grid = np.linspace(0, r_domain, num=self.npts)
        self.t_mesh, self.r_mesh = np.meshgrid(self.t_grid, self.r_grid)
        ## initializing primatives
        self.rho = np.ones_like(self.t_mesh) * self.rho0_kgpm3
        self.v   = np.zeros_like(self.t_mesh)
        self.p   = np.ones_like(self.t_mesh) * self.press0_pa

        ## determining what variables are within the shock
        shock_loc = self.r_t(self.t_mesh)
        is_in_shock = (self.r_mesh < shock_loc) & (self.t_mesh > 0.0)
        xi = np.zeros_like(self.r_mesh)
        xi[is_in_shock] = self.r_mesh[is_in_shock] / shock_loc[is_in_shock]

        ## converting xi to primatives
        if np.any(is_in_shock):
            xi_in = xi[is_in_shock]
            t_in = self.t_mesh[is_in_shock]
            r_in = self.r_mesh[is_in_shock]
            rho_in = self.rho0_kgpm3 * self.g_xi(xi_in)
            v_in = (2.0 * r_in / (5.0 * t_in)) * self.v_xi(xi_in)
            # strong-shock post-shock pressure (without ambient pressure)
            d_in = 2.0 * shock_loc[is_in_shock] / (5.0 * t_in)
            p_shock = 2.0 / (self.gamma + 1.0) * self.rho0_kgpm3 * d_in**2
            p_in = self.press0_pa + p_shock * self.p_ratio_xi(xi_in)
            self.rho[is_in_shock] = rho_in
            self.v[is_in_shock]   = v_in
            self.p[is_in_shock]   = p_in

        # guard against any remaining non-finite values
        self.rho = np.where(np.isfinite(self.rho), self.rho, self.rho0_kgpm3)
        self.v = np.where(np.isfinite(self.v), self.v, 0.0)
        self.p = np.where(np.isfinite(self.p), self.p, self.press0_pa)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.e = self.p / (self.rho * (self.gamma - 1)) + 0.5 * self.v**2
        self.e = np.where(np.isfinite(self.e), self.e, 0.0)
        if debug: print("Primative variables calculated")

    # interpolating Z, V, G, and p/p_shock vs xi
    def z_xi(self, xi): return np.interp(xi, self.xi_arr[::-1], self.z_profile[::-1])
    def v_xi(self, xi): return np.interp(xi, self.xi_arr[::-1], self.v_profile[::-1])
    def g_xi(self, xi): return np.interp(xi, self.xi_arr[::-1], self.g_profile[::-1])
    def p_ratio_xi(self, xi): return np.interp(xi, self.xi_arr[::-1], self.p_over_p1[::-1])
    # interpolating
    def v_grad_xi(self, xi): return np.interp(xi, self.__xi_mid, self.__v_grad)
    def v_grad2_xi(self, xi): return np.interp(xi, self.__xi_mid2, self.__v_grad2)

    def r_t(self, t: float):
        ## function determining shock wave position as a function of time
        return self.beta * (self.e_blast_j * t**2 / self.rho0_kgpm3)**(1./5.)
    
    def d_t(self, t: float):
        """ function for determining shock speed as a function of time. """
        return 2 * self.beta / 5.0 * (self.e_blast_j / (self.rho0_kgpm3 * t**3))**(1./5.)
    
    def vrt_func(self, t, r):
        """ Return the flow velocity as a function of radial distance and time """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            return 0
        else:
            xi = r / r_shock_front
            return (2 * r / (5 * t)) * self.v_xi(xi)
    
    def rhort_func(self, t, r):
        """ Return the flow density as a function of radial distance and time """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            return self.rho0_kgpm3
        else:
            xi = r / r_shock_front
            return self.rho0_kgpm3 * self.g_xi(xi)

    def prt_func(self, t, r):
        """ Return the flow pressure as a function of radial distance and time """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            return self.press0_pa
        else:
            xi = r / r_shock_front
            d = 2.0 * r_shock_front / (5.0 * t)
            p_shock = 2.0 / (self.gamma + 1.0) * self.rho0_kgpm3 * d**2
            return self.press0_pa + p_shock * self.p_ratio_xi(xi)
    
    def flow_funcs(self, t, r):
        """ Return the flow density, pressure, and velocity as a function of radial distance and time """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            rho = self.rho0_kgpm3
            press = self.press0_pa
            vel = 0.0
        else:
            xi = r / r_shock_front
            rho = self.rhort_func(t, r)
            d = 2.0 * r_shock_front / (5.0 * t)
            p_shock = 2.0 / (self.gamma + 1.0) * self.rho0_kgpm3 * d**2
            press = self.press0_pa + p_shock * self.p_ratio_xi(xi)
            vel = (2 * r / (5 * t)) * self.v_xi(xi)
        return np.array([rho, press, vel])
    

    def dvrdtrt_func(self, t, r):
        """ Return the partial time derivative of the radial velocity """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            return 0.0
        else:
            xi = r / r_shock_front
            return (-2 * r / (5 * t **2 ) ) * (self.v_xi(xi) + 2. / 5. * xi * self.v_grad_xi(xi) )

    def grad_p_func(self, t, r):
        """ Estimate the radial pressure gradient from the momentum equation """
        r_shock_front = self.r_t(t)
        if r > r_shock_front:
            return 0.0
        else:
            xi = r / r_shock_front
            rho_flow = self.rhort_func(t, r)
            # Material derivative Du/Dt = du/dt + u du/dr
            duf_dt = self.dvrdtrt_func(t, r) + \
                (2.0 / (5.0 * t)) * self.vrt_func(t, r) * \
                (self.v_xi(xi) + xi * self.v_grad_xi(xi))
            del2_u_flow = (1. / (5 * r * t)) * (4 * self.v_xi(xi) + 8 * xi * self.v_grad_xi(xi) + 2 * xi**2 * self.v_grad2_xi(xi) )
            return -rho_flow * duf_dt + self.mu_pas * del2_u_flow
        

    def disp_fields(self):
        """ Display the field variables as functions of space and time """
        fig, axes = plt.subplots(nrows=2, ncols=2)
        def field(ax, val, desc, log_plot=False):
            if log_plot: norm='log'
            else: norm='linear'
            cs = ax.pcolormesh(1000*self.t_mesh, self.r_mesh, val,
                           norm=norm, cmap='jet')
            fig.colorbar(cs, ax=ax, label=desc)

        field(axes[0][0], self.rho, r"density ($kg/m^3$)")
        field(axes[1][0], self.v,   r"velocity ($m/s$)", log_plot=True)
        field(axes[0][1], self.p,   r"Pressure ($Pa$)", log_plot=True)
        field(axes[1][1], self.e,   r"Specific Energy ($J/kg$)", log_plot=True)
        axes[1][0].set_xlabel('time (ms)')
        axes[1][1].set_xlabel('time (ms)')
        axes[0][0].set_ylabel('distance (m)')
        axes[1][0].set_ylabel('distance (m)')


    def plot_disc_times(self, outevery=10):
        """ Plot each variable at discrete times """
        fig, axes = plt.subplots(nrows=2, ncols=2)
        t_grid_ms = self.t_grid * 1000
        for it, t_temp in enumerate(t_grid_ms):
            if it % outevery == 0:
                axes[0][0].plot(self.r_grid, self.rho[:,it], label=f"t={t_temp:.2f}ms")
                axes[1][0].plot(self.r_grid, self.v[:,it], label=f"t={t_temp:.2f}ms")
                axes[0][1].semilogy(self.r_grid, self.p[:,it], label=f"t={t_temp:.2f}ms")
                axes[1][1].semilogy(self.r_grid, self.e[:,it], label=f"t={t_temp:.2f}ms")
        
        axes[1][0].set_xlabel('distance (m)')
        axes[1][1].set_xlabel('distance (m)')
        axes[0][0].set_ylabel(r'density ($kg/m^3$)')
        axes[1][0].set_ylabel(r'velocity ($m/s$)')
        axes[0][1].set_ylabel(r'Pressure ($Pa$)')
        axes[1][1].set_ylabel(r'Specific Energy ($J/kg$)')
        for ax in axes.flatten():
            ax.grid(True)


    def plot_self_similar(self):
        """ Plot results of self-similar solution to the Taylor-Von Neumann-Sedov blast problem"""
        fig, axes = plt.subplots(nrows=4)
        def each_plot(ax, val, desc, log_plot=False):
            if log_plot:
                ax.semilogy(self.xi_arr, val)
            else:
                ax.plot(self.xi_arr, val)
            ax.set_ylabel(desc)
            ax.grid(True)
        
        each_plot(axes[0], self.z_profile, r"$Z(\xi)$", log_plot=True)
        each_plot(axes[1], self.v_profile, r"$V(\xi)$")
        each_plot(axes[2], self.g_profile, r"$G(\xi)$")
        each_plot(axes[3], np.linalg.norm(self.residuals, axis=1), r"$residuals(\xi)$", log_plot=True)
        axes[3].set_xlabel(r'$\xi$')


    def plot_scaled_sol(self):
        """ Plot the scaled, self-similar solution rho/rho_2, v/v_2, p/p_2 """
        fig, ax = plt.subplots()
        # plotting rho/rho_1, v/v_1, and p/p_1 on the same axis because they range from zero to 1
        ax.plot(self.xi_arr, self.rho_over_rho1, "C0", label=r'$\rho/\rho_2$')
        ax.plot(self.xi_arr, self.v_over_v1, "C1", label=r'$v/v_2$')
        ax.plot(self.xi_arr, self.p_over_p1, "C2", label=r'$p/p_2$')
        ax.set_xlabel(r"$\xi$")
        ax.grid(True)
        ax.legend(loc='center left')
        ax.set_ylim([0,1.05])

        ## plotting temperature on another axis
        ax2 = ax.twinx()
        ax2.plot(self.xi_arr, self.t_over_t1, 'r', label=r'$T/T_2$')
        ax2.legend(loc='upper center')


if __name__ == '__main__':
    #%%
    e_blast_j  = 1e10   ## blast energy
    r_domain_m = 20     ## domain of the problem

    ts = TaylorSol(method='TNC')
    ts.solve(e_blast_j, r_domain_m, time_interval='quadratic', debug=True)
    ts.plot_self_similar()
    ts.disp_fields()
    ts.plot_disc_times()
    ts.plot_scaled_sol()

    #%% save the results to array to use in C
    fout_name = "TVNS_coeffs.txt"
    gammas = np.arange(1.10, 1.76, 0.03)
    npts_out = ts.npts
    with open(fout_name, 'w') as fout:
        fout.write(f"const double xi_arr[{npts_out}] =" + '{' + ', '.join(map(str, ts.xi_arr)) + "};\n")
        fout.write(f"const double gammas[{gammas.size}] =" + '{' + ', '.join(map(str, gammas)) + "};\n")
        fout.write(f"const double TVNS_coefs[{gammas.size}][{npts_out}] = " + "{\n")
        for gamma_tmp in gammas:
            ts_g = TaylorSol(gamma=gamma_tmp)
            v_arr = ts_g.sols[:, 1]
            fout.write("{" + ', '.join(map(str, v_arr)) + "}, \n")
        fout.write("};\n")
