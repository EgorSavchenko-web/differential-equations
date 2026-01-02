# BVP Solver: Collocation and Galerkin Methods

This Python script implements and compares multiple numerical methods for solving a second-order boundary value problem (BVP). It provides both exact and approximate solutions using different computational techniques.

## Problem Statement

The code solves the following second-order linear ordinary differential equation with boundary conditions:

```
y'' + 3y' + y = 1
y(0) = 0, y(1) = 1
```

## Methods Implemented

### 1. **Exact Numerical Solution** (`exact_solution()`)

- Uses SciPy's `solve_bvp` function to obtain a high-accuracy numerical solution
- Converts the second-order ODE to a first-order system
- Serves as the reference solution for error comparison

### 2. **Collocation Method** (`collocation_method()`)

- Approximates the solution using basis functions that satisfy boundary conditions
- Enforces the differential equation at specific collocation points
- Uses symbolic computation with SymPy to solve for coefficients

### 3. **Galerkin Method** (`galerkin_method()`)

- A weighted residual method using the same basis functions as weight functions
- Enforces orthogonality of the residual to the basis functions
- Solves integral equations to determine coefficients

### 4. **Additional Analytical Approximations**

- Two pre-defined functions from literature for comparison
- `additional_function_1`: Polynomial approximation from paper
- `additional_function_2`: Simple rational function approximation

## Features

- **Automatic Solution Generation**: Computes solutions using all implemented methods
- **Visual Comparison**: Plots all solutions on a single graph with clear formatting
- **Error Analysis**: Computes and displays maximum absolute errors relative to the exact solution
- **Symbolic Computation**: Uses SymPy for analytical manipulations in collocation and Galerkin methods
- **Customizable**: Parameters like number of basis functions can be adjusted

## Code Structure

```python
# Main functions:
exact_solution()              # Reference solution using solve_bvp
collocation_method(n)         # Collocation with n basis functions
galerkin_method(n)            # Galerkin with n basis functions
additional_function_1(x)      # Predefined polynomial approximation
additional_function_2(x)      # Predefined rational approximation
plot_all_solutions()          # Main plotting and comparison routine
```

## Customization

### Adjusting Method Parameters

```python
# Modify the number of basis functions:
y_collocation = collocation_method(4)  # Use 4 basis functions
y_galerkin = galerkin_method(3)        # Use 3 basis functions
```

### Changing the Problem

To solve a different BVP, modify:

1. The ODE in `ode()` function within `exact_solution()`
2. The boundary conditions in `bc()` function
3. The residual equations in `collocation_method()` and `galerkin_method()`
4. The basis functions to satisfy homogeneous boundary conditions

## Theory

### Basis Functions

The code uses basis functions of the form:

```
φ_i(x) = x(1-x)x^i
```

These automatically satisfy the homogeneous boundary conditions (zero at x=0 and x=1).

### Solution Structure

The approximate solution is constructed as:

```
y_approx(x) = x + Σ c_i * φ_i(x)
```

where the `x` term ensures the non-homogeneous boundary conditions are satisfied.

## Limitations

1. **Linear Problems**: The current implementation is designed for linear ODEs
2. **Fixed Interval**: Solutions are computed on [0, 1]
3. **Dirichlet BCs**: Assumes boundary conditions of the form y(a)=A, y(b)=B
4. **Symbolic Limitations**: Large numbers of basis functions may slow down symbolic computations

## Extending the Code

To extend this code for other problems:

1. **Different ODEs**: Modify the residual equations in both methods
2. **Other Boundary Conditions**: Adjust basis functions and the particular solution part
3. **Additional Methods**: Implement new solution techniques following the existing pattern
4. **Error Metrics**: Add other error measures (L2 norm, relative error, etc.)
