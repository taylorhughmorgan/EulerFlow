#!/usr/bin/env/python
"""
Author: Hugh Morgan
Date: 2024-09-02
Description: unit test on Sedov blast solver
"""
from numpy import all

from eulerflow import SedovBlast


def test_sedov_1d():
    len_scale_m = 1         # length scale of the problem
    domain_len_m = 10       # size of the domain
    p_amb_pa = 101325       # ambient air pressure
    p_expl_pa = 60*p_amb_pa # Explosive pressure
    r_expl_m = 2.0          # radius of explosion
    t_fin_s  = 0.010        # final simulation time
    rho_amb_kgpm3=1.225     # ambient air density
    orders = 2              # order of solution

    blast = SedovBlast(len_scale_m, domain_len_m, r_expl_m, p_expl_pa, t_fin_s,
                    p0_pa=p_amb_pa, rho0_kgpm3=rho_amb_kgpm3, order=orders)
    blast.solve()
    blast.plot_disc_times()
    blast.disp_fields()
    assert all(blast.p > 0) and blast.p.max() < 2.0 * p_expl_pa

def test_default_origin_symmetry_bcs():
    blast = SedovBlast(1.0, 10.0, 2.0, 60 * 101325, 0.010, order=2)
    for key in ("rho", "u", "e"):
        assert blast.bcs[key] == ["reflective", "gradient:0"]


def test_weak_shock():
    len_scale_m = 1         # length scale of the problem
    domain_len_m = 20       # size of the domain
    p_amb_pa = 101325       # ambient air pressure
    p_expl_pa = 10*p_amb_pa # Explosive pressure
    r_expl_m = 2.0          # radius of explosion
    t_fin_s  = 0.04         # final simulation time
    rho_amb_kgpm3=1.225     # ambient air density
    orders = 2              # order of solution

    blast = SedovBlast(len_scale_m, domain_len_m, r_expl_m, p_expl_pa, t_fin_s,
                    p0_pa=p_amb_pa, rho0_kgpm3=rho_amb_kgpm3, order=orders)
    blast.solve()
    blast.plot_disc_times()
    blast.disp_fields()
    assert all(blast.p > 0) and blast.p.max() < 2.0 * p_expl_pa

if __name__ == '__main__':
    test_sedov_1d()
    #test_weak_shock()