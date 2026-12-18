#!/usr/bin/env python
"""
Author: Hugh Morgan
Date: 2024-08-26
Description: Jameson-Schmidt-Turkel (JST) central-difference flux and artificial
dissipation terms for the 1D Euler equations.
"""
import numpy as np


def d3dx3_fwd(y: np.array):
    """Third-order spatial difference at j+1/2, forward stencil.

    Returns an array of length N-2 (one value per cell/face pair of a ghost
    grid of length N).
    """
    y = np.asarray(y)
    d3ydx3 = np.zeros(y.size - 2)
    d3ydx3[:-1] = (y[3:] - 3 * y[2:-1] + 3 * y[1:-2] - y[:-3])
    d3ydx3[-1] = (y[-1] - 3 * y[-2] + 3 * y[-3] - y[-4])
    return d3ydx3


def d3dx3_bkwd(y: np.array):
    """Third-order spatial difference at j-1/2, backward stencil.

    Returns an array of length N-2 (one value per cell/face pair of a ghost
    grid of length N).
    """
    y = np.asarray(y)
    d3ydx3 = np.zeros(y.size - 2)
    # First entry uses a forward fallback (no y[-1] ghost available)
    d3ydx3[0] = (y[3] - 3 * y[2] + 3 * y[1] - y[0])
    # Interior cells: W_{j+1} - 3 W_j + 3 W_{j-1} - W_{j-2}
    d3ydx3[1:] = (y[3:] - 3 * y[2:-1] + 3 * y[1:-2] - y[:-3])
    return d3ydx3


def jst_2nd_order_euler_flux(f: np.array):
    """ Calculate the second-order central Euler flux difference Q_j """
    q_j = []
    for f_temp in f:
        hbar_jphalf = (f_temp[2:] + f_temp[1:-1]) / 2
        hbar_jmhalf = (f_temp[1:-1] + f_temp[:-2]) / 2
        q_j.append(hbar_jphalf - hbar_jmhalf)
    return q_j


def jst_dissip_flux(w: np.array,
                    p: np.array,
                    u: np.array,
                    cs: np.array,
                    alpha: list,
                    beta: list,
                    ):
    """ Calculate dissipation flux using the JST method """
    d_j = []
    n = len(u) - 2  # number of interior cells

    ## pressure sensor at interior cell centres (ghost index 1..n)
    nu_cell = np.abs((p[2:] - 2 * p[1:-1] + p[:-2]) /
                     (p[2:] + 2 * p[1:-1] + p[:-2] + 1e-300))

    ## face sensors: max of adjacent cell sensors
    nu_right = np.concatenate((nu_cell[1:], nu_cell[-1:]))
    nu_left = np.concatenate((nu_cell[:1], nu_cell[:-1]))
    s_jphalf = np.maximum(nu_cell, nu_right)
    s_jmhalf = np.maximum(nu_cell, nu_left)

    ## maximum wave speed of the system
    speed = np.abs(u) + cs
    r_jphalf = (speed[2:] + speed[1:-1]) / 2
    r_jmhalf = (speed[1:-1] + speed[:-2]) / 2

    eps2_jphalf = np.minimum(alpha[0] * np.ones(n), alpha[1] * s_jphalf)
    eps2_jmhalf = np.minimum(alpha[0] * np.ones(n), alpha[1] * s_jmhalf)
    eps4_jphalf = np.maximum(np.zeros(n), beta[0] - beta[1] * eps2_jphalf)
    eps4_jmhalf = np.maximum(np.zeros(n), beta[0] - beta[1] * eps2_jmhalf)

    for w_temp in w:
        ## first derivative of the state vector
        delta_w_jphalf = w_temp[2:] - w_temp[1:-1]
        delta_w_jmhalf = w_temp[1:-1] - w_temp[:-2]
        ## third derivative of the state vector, fwd differencing for j+1/2 and backward for j-1/2
        delta3_w_jphalf = d3dx3_fwd(w_temp)
        delta3_w_jmhalf = d3dx3_bkwd(w_temp)

        ## artificial dissipation terms
        d_jphalf = eps2_jphalf * r_jphalf * delta_w_jphalf - \
            eps4_jphalf * r_jphalf * delta3_w_jphalf
        d_jmhalf = eps2_jmhalf * r_jmhalf * delta_w_jmhalf - \
            eps4_jmhalf * r_jmhalf * delta3_w_jmhalf
        d_j.append(d_jphalf - d_jmhalf)

    return d_j
