# CO2 Diffusion in Porous Materials — Code Documentation

## Overview

This code solves the 1D diffusion equation with spatially varying diffusivity and Robin/no-flux boundary conditions, modeling CO2 transport in a porous material. It implements both FTCS (explicit) and Crank-Nicolson (implicit) finite difference schemes.

## Dependencies

- Python 3.10+
- NumPy
- SciPy
- Matplotlib
- tqdm 

Install with:
```
pip install numpy scipy matplotlib tqdm
```

## How to Run

### 1. Validation Tests
```
jupyter notebook validation_tests.ipynb
```
Runs all five test cases and produces `validation_tests.png`.

### 2. Convergence Study
```
python convergence_study.py
```
Produces `convergence_study.png`.

### 3. Full 180-Day Simulation
```
jupyter notebook final_simulation.ipynb
```
Produces `problem3_combined.png`.