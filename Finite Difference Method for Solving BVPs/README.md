# Boundary Value Problem Solver: Finite Difference Method

A Python implementation for solving a second-order boundary value problem using the finite difference method, with verification against SciPy's `solve_bvp` function.

## Problem Statement

Solves the ordinary differential equation:

```
y'' - 2y' - y/x = 3
```

with boundary conditions:

- Left boundary: `y(a) = 2` at `x = 0.2`
- Right boundary: `0.5*y(b) - y'(b) = 1` at `x = 0.5`

## Features

- Implements finite difference discretization of the BVP
- Constructs and solves the resulting linear system
- Compares results with SciPy's `solve_bvp` solver
- Visualizes both solutions for comparison
- Computes and displays the maximum error between methods

## Method Details

### Finite Difference Scheme

The ODE is discretized using central differences:

- Second derivative: `y'' ≈ (y_{i-1} - 2y_i + y_{i+1})/h²`
- First derivative: `y' ≈ (y_{i+1} - y_{i-1})/(2h)`

This leads to the discretized equation at interior points:

```
(1 + h)*y_{i-1} + (-2 - h²/x_i)*y_i + (1 - h)*y_{i+1} = 3h²
```

### Boundary Conditions

1. **Left boundary (Dirichlet)**: `y₀ = 2`
2. **Right boundary (mixed)**: `0.5*y_N - y'_N = 1`
   - Discretized using forward difference: `y'_N ≈ (-y_{N-2} + 4y_{N-1} - 3y_N)/(2h)`

### Numerical Parameters

- Domain: `[0.2, 0.5]`
- Number of grid points: `N = 100`
- Grid spacing: `h = 0.003`

## Code Structure

The main steps in the code:

1. **Setup**: Define parameters and create grid
2. **Matrix Construction**: Build the coefficient matrix A and right-hand side vector b
3. **Solve**: Use `np.linalg.solve` to obtain the finite difference solution
4. **Verification**: Solve the same problem using SciPy's `solve_bvp`
5. **Visualization**: Plot both solutions and compare
6. **Error Analysis**: Compute maximum absolute error

## Output

The script generates:

1. A plot of the finite difference solution
2. A comparison plot showing both solutions
3. Console output of the maximum error between methods

## Limitations

- The current implementation uses a fixed grid size
- The right boundary condition discretization uses a three-point stencil
- Linear system solution uses direct inversion (may be inefficient for very large N)

## Possible Extensions

1. Add adaptive grid refinement
2. Implement iterative solvers for large systems
3. Add convergence analysis with varying grid sizes
4. Extend to nonlinear BVPs
5. Add parameter studies
