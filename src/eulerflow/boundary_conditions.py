# -*- coding: utf-8 -*-
"""
Created on Fri Sep  6 14:33:35 2024

@author: Hugh Morgan
"""
valid_bcs = ['reflective', 'gradient', 'constant', 'extrapolated']

def agnostic_bc(ids, bc_id):
    """ Boundary condition agnostic to upper or lower bound """
    if bc_id == 'reflective':
        def apply_bcs(u, grid):
            u[ids[0]]   = -u[ids[1]]
            
    elif 'gradient' in bc_id: 
        val = float( bc_id.split(':')[1] )
        def apply_bcs(u, grid):
            dx = grid[ids[1]] - grid[ids[0]]
            u[ids[0]]   = u[ids[1]] + val * dx
            
    elif bc_id == 'extrapolated':
        def apply_bcs(u, grid):
            u[ids[0]]   = 2 * u[ids[1]] - u[ids[2]]
            
    elif 'constant' in bc_id:
        val = float(bc_id.split(':')[1])
        def apply_bcs(u, grid):
            u[ids[0]] = val
    else:
        raise Exception(f"Boundary condition '{bc_id}' has not been implemented. Valid options are {valid_bcs}.")
    
    return apply_bcs
    

def generate_bcs_1d(bc_lower: str, bc_upper: str):
    """ Apply Boundary conditions. """
    ## boundary conditions on the lower bound
    id_lower = [0, 1, 2]
    apply_lower_bcs = agnostic_bc(id_lower, bc_lower)
    
    ## boundary conditions on the upper bound
    id_upper = [-1, -2, -3]
    apply_upper_bcs = agnostic_bc(id_upper, bc_upper)
    
    ## combine them into a single boundary condition
    def apply_bcs(u, grid):
        apply_lower_bcs(u, grid)
        apply_upper_bcs(u, grid)
        
    return apply_bcs