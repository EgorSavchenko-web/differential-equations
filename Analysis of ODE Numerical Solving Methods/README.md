# ODE Numerical Solver: Comparative Analysis

A Python tool for solving first-order ordinary differential equations (ODEs) using multiple numerical methods, with comparison against an analytical solution. This implementation focuses on the specific ODE: `y' = 0.2y + 0.8/x` with initial condition `y(1) = 2` on the interval `[1, 1.3]`.

## Features

- **Multiple Numerical Methods**:

  - Explicit Euler Method
  - 4th-order Runge-Kutta (RK4)
  - 4th-order Adams-Bashforth-Moulton predictor-corrector
  - Picard Iteration Method (with trapezoidal integration)
  - SciPy's `solve_ivp` (RK45) for reference

- **Analytical Solution**: Uses integrating factor method with exponential integral functions

- **Comprehensive Output**:

  - Max absolute errors for each method
  - Final values at endpoint
  - Visualization of all solutions
  - CSV export capability

- **Flexible Configuration**:
  - Adjustable number of mesh points
  - Configurable Picard iterations
  - Headless operation support

## Mathematical Background

### Problem Definition

Solve the first-order linear ODE:

```
dy/dx = 0.2y + 0.8/x,   y(1) = 2,   x ∈ [1, 1.3]
```

### Analytical Solution

The exact solution is obtained using an integrating factor:

```
y(x) = exp(0.2x) * [0.8 * Ei(-0.2x) + C]
```

where `Ei` is the exponential integral function and `C` is determined from the initial condition.

### Numerical Methods

1. **Explicit Euler**: First-order, simple but less accurate
2. **Runge-Kutta 4 (RK4)**: Fourth-order, high accuracy
3. **Adams-Bashforth-Moulton**: 4-step predictor-corrector method
4. **Picard Iteration**: Fixed-point iteration with numerical integration
5. **SciPy solve_ivp**: Adaptive RK45 method for reference

## Output

### Console Output

The program displays:

- Maximum absolute errors for each method compared to analytical solution
- Final values at x = 1.3 for all methods

### Visual Output

A plot showing all numerical solutions together with the analytical solution:

- Each method in a distinct color/style
- Legend identifying each curve
- Grid for easy comparison
- Title and axis labels

### Data Export

- **CSV Format**: Contains columns for x, and each method's y-values
- **Plot Images**: PNG or PDF format with publication-quality resolution

## Code Structure

```
ode_solver.py
├── Main Functions:
│   ├── f(x, y)                     # ODE right-hand side
│   ├── y_analytical()              # Exact solution
│   ├── explicit_euler()            # Euler method
│   ├── rk4()                       # Runge-Kutta 4
│   ├── adams_bashforth_moulton_4() # Adams predictor-corrector
│   ├── picard_iterations()         # Picard method
│   ├── max_abs_error()             # Error calculation
│   ├── save_to_csv()               # CSV export
│   └── plot_all()                  # Visualization
└── main()                          # Argument parsing and execution
```

## Performance Notes

- **Accuracy**: RK4 and Adams methods typically show highest accuracy
- **Stability**: Euler method may show significant errors with coarse grids
- **Convergence**: Picard method converges with increasing iterations
- **Computation Time**: All methods are efficient for this 1D ODE

## Limitations

- Currently hard-coded for the specific ODE `y' = 0.2y + 0.8/x`
- Fixed interval [1, 1.3] and initial condition y(1) = 2
- Uniform mesh spacing (non-adaptive)

## Extending the Code

To solve different ODEs:

1. Modify the `f(x, y)` function definition
2. Update the analytical solution in `y_analytical()` if available
3. Adjust initial conditions and interval in `main()`
