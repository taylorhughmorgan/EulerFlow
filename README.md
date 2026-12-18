# EulerFlow
## Description
Solve the Euler (Compressible, inviscid Navier Stokes) equations in cartesian, cylindrical, and spherical coordinates in python. Validation is done through the self-similar to the solution, described as the Taylor-Von Neumann-Sedov solution.

## Numerical Methods for the Euler Solution

## Example
### Import Libraries
For this simple example, we're going to use `SedovBlast`, which handles setting up the dimensionless problem. Using SI units to solve the Euler equations slows down the problem significanly and leads to numerical instability. It utilizes a MUSCL-HLLC finite volume scheme for spatial discretization and `scipy.integrate.solve_ivp` for the time integration. The boundary conditions at the origin are reflective and transmissive at the exit. Unit tests have shown that the wave transmits easily through the end and that the wave reflects at the origin.
```python
from eulerflow import SedovBlast
```

### Set Up Blast Scenario
```python
len_scale_m = 1    # length scale of the problem
domain_len_m = 10   # size of the domain
p_amb_pa = 101325   # ambient air pressure
p_expl_pa = 20*p_amb_pa # Explosive pressure
r_expl_m = 3        # radius of explosion
t_fin_s  = 0.010    # final simulation time
rho_amb_kgpm3 = 1.225 # ambient air density
order = 2          # order of solution
```
We look at a blast solition over the domain 0 to 10 meters. We scale the parameters by 1 meter, but values 1-10 are acceptable. We set the ambient pressure and density to STP: `p_amb_pa=101325` and `rho_amb_kgpm3=1.225`. The Explosion is centered at the origin at t=0, and has a radius of 3 meters. We allow the solution to solve for 10 miliseconds, and set order=2 (spherical coordinates). order=0 indicates cartesian coordinates, and order=1 indicates cylindrical coordinates.

### Run Simulation
`SedovBlast` converts the SI coordinates, time, and thermodynamic parameters into dimensionless units. `SedovBlast.solve()` takes the argument of method, which is the time integration scheme for `scipy.integrate.solve_ivp`. The solution should converge in a few seconds.
```python
blast = SedovBlast(len_scale_m, domain_len_m, r_expl_m, p_expl_pa, t_fin_s,
                   p0_pa=p_amb_pa, rho0_kgpm3=rho_amb_kgpm3, order=order)
blast.solve(method='RK45')
```

### Analyze Results
We can then view the fields as density plots or at discrete times.
```python
blast.disp_fields()      ## density plots of the field
blast.plot_disc_times()  ## plot at discrete times
```
## Taylor-Von Neumann-Sedov Analytical Solution

## To-Do
Other goals I have with this project:
 - solve the euler equation with other flux integration schemes (Roe, etc)
 - simple PDEs as unit tests such as the wave and diffusion equation
 - Basset-Oseen equation (transient, compressible, particle-laden flow)
 - Coupled Euler equations with combustion
 - Full Navier-Stokes equations
 - quasi-1D Euler, with cross-sectional area variation
 - etc
