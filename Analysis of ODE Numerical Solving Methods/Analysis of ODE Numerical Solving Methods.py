import argparse
import numpy as np
import math
from scipy import integrate, special
import matplotlib.pyplot as plt
import csv

# Equation right side
def f(x, y):
    return 0.2 * y + 0.8 / x

# Analytical solution using integrating factor
def y_analytical(x, x0=1.0, y0=2.0):
    C = y0 * math.exp(-0.2 * x0) - 0.8 * special.expi(-0.2 * x0)
    return np.exp(0.2 * x) * (0.8 * special.expi(-0.2 * x) + C)

# Explicit Euler`s method
def explicit_euler(f, x, y0):
    y = np.zeros_like(x, dtype=float) # Array initialization
    y[0] = y0
    for n in range(len(x) - 1): # Iterative implementation of Euler`s method
        h = x[n+1] - x[n]
        y[n+1] = y[n] + h * f(x[n], y[n]) # Values of y are elements of the array
    return y

# 4th-order Runge-Kutta
def rk4(f, x, y0):
    y = np.zeros_like(x, dtype=float) # Array initialization
    y[0] = y0
    for n in range(len(x) - 1): # Iterative implementation of Runge-Kutta method
        h = x[n+1] - x[n]
        k1 = f(x[n], y[n])
        k2 = f(x[n] + h/2, y[n] + h/2 * k1)
        k3 = f(x[n] + h/2, y[n] + h/2 * k2)
        k4 = f(x[n] + h, y[n] + h * k3)
        y[n+1] = y[n] + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    return y

# 3th-order Adam`s predictor-corrector
def adams_bashforth_moulton_4(f, x, y0):
    npoints = len(x)
    # If not enough points for a 3-step method, fallback to RK4
    if npoints < 3:
        return rk4(f, x, y0)
    y = np.zeros(npoints, dtype=float) # Array initialization
    # Need first 3 values to start a 3-step method from Runge-Kutta
    y[:3] = rk4(f, x[:3], y0)[:3]

    for n in range(2, npoints - 1):
        h = x[n+1] - x[n]
        f_n  = f(x[n],   y[n])
        f_n1 = f(x[n-1], y[n-1])
        f_n2 = f(x[n-2], y[n-2])
        # Predictor
        y_pred = y[n] + h/12.0 * (23.0*f_n - 16.0*f_n1 + 5.0*f_n2)
        # Evaluate f at predicted point
        f_pred = f(x[n+1], y_pred)
        # Corrector
        y[n+1] = y[n] + h/24.0 * (9.0*f_pred + 19.0*f_n - 5.0*f_n1 + 1.0*f_n2)
    return y


# Picard iterations
# We approximate:     y(x) = y0 + ∫[x0→x] f(t, y(t)) dt
# using the composite trapezoidal rule on the given mesh x.
# On each iteration k, we use the previous approximation.
def picard_iterations(f, x, y0, iterations=4):
    # Initialize y^(0)(x) ≡ y0 as a constant function over the mesh
    yk = np.full_like(x, y0, dtype=float)
    # Perform several Picard iterations
    for _ in range(iterations):
        # Compute f(x_i, y^(k)(x_i)) for all grid points
        integrand = np.array([f(xi, yi) for xi, yi in zip(x, yk)])
        # Initialize array for cumulative integral values
        cumint = np.zeros_like(x, dtype=float)
        # Integrate step by step using the trapezoidal rule
        # cumint[i] ≈ ∫_{x0}^{x_i} f(t, y^(k)(t)) dt
        for i in range(1, len(x)):
            dx = x[i] - x[i-1]
            cumint[i] = cumint[i-1] + 0.5 * (integrand[i-1] + integrand[i]) * dx
        # Update y^(k+1)(x) = y0 + cumulative integral values
        yk = y0 + cumint
    # Return the last approximation y^(iterations)
    return yk


# Helper: max absolute error between numerical and analytical values on mesh
def max_abs_error(y_num, y_true):
    return np.max(np.abs(y_num - y_true))

# Save results to CSV
def save_to_csv(filename, x, datasets, headers):
    # datasets is a list of arrays in the same shape as x
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x'] + headers)
        for i in range(len(x)):
            row = [x[i]] + [ds[i] for ds in datasets]
            writer.writerow(row)

# Plotting function
def plot_all(x, y_picard, y_euler, y_rk4, y_adams, y_solve_ivp, y_analytical, show=True, save_path=None):
    plt.figure(figsize=(10,6))
    plt.plot(x, y_picard, label='Picard')
    plt.plot(x, y_euler, label='Euler (explicit)')
    plt.plot(x, y_rk4, label='RK4')
    plt.plot(x, y_adams, label='Adams-Bashforth-Moulton (4-step)')
    plt.plot(x, y_solve_ivp, '--', label='solve_ivp (RK45)')
    plt.plot(x, y_analytical, ':', label='Analytical')
    plt.title("Solutions of y' = 0.2 y + 0.8/x, y(1)=2 on [1, 1.3]")
    plt.xlabel('x')
    plt.ylabel('y(x)')
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved plot to {save_path}")
    if show:
        plt.show()
    else:
        plt.close()

# Main function
def main():
    parser = argparse.ArgumentParser(description='Solve ODE y\' = 0.2*y + 0.8/x, y(1)=2 using multiple methods')
    parser.add_argument('--N', type=int, default=120, help='number of uniform steps on [1,1.3] (default 120)')
    parser.add_argument('--picard', type=int, default=6, help='number of Picard iterations (default 6)')
    parser.add_argument('--save', type=str, default=None, help='save plot to given filename (PNG/PDF)')
    parser.add_argument('--csv', type=str, default=None, help='save numeric results to CSV file')
    parser.add_argument('--no-show', action='store_true', help='do not show the matplotlib window (useful for headless)')
    args = parser.parse_args()

    x0 = 1.0
    y0 = 2.0
    xf = 1.3

    N = args.N
    x = np.linspace(x0, xf, N+1)

    # Compute solutions
    y_euler = explicit_euler(f, x, y0)
    y_rk4 = rk4(f, x, y0)
    y_adams = adams_bashforth_moulton_4(f, x, y0)
    y_picard = picard_iterations(f, x, y0, iterations=args.picard)

    sol = integrate.solve_ivp(lambda t, y: f(t, y), (x0, xf), [y0], t_eval=x, method='RK45')
    y_solve_ivp = sol.y[0]

    y_an = y_analytical(x, x0, y0)

    # Print summary errors and final values
    print('\nMax absolute errors vs analytical on mesh:')
    print(f" Euler: {max_abs_error(y_euler, y_an):.6e}")
    print(f" RK4:   {max_abs_error(y_rk4, y_an):.6e}")
    print(f" Adams: {max_abs_error(y_adams, y_an):.6e}")
    print(f" Picard ({args.picard} it): {max_abs_error(y_picard, y_an):.6e}")
    print(f" solve_ivp: {max_abs_error(y_solve_ivp, y_an):.6e}")

    print('\nValues at x = {:.6f}:'.format(x[-1]))
    print(f" Analytical: {y_an[-1]:.12f}")
    print(f" Euler:      {y_euler[-1]:.12f}")
    print(f" RK4:        {y_rk4[-1]:.12f}")
    print(f" Adams:      {y_adams[-1]:.12f}")
    print(f" Picard({args.picard}):  {y_picard[-1]:.12f}")
    print(f" solve_ivp:  {y_solve_ivp[-1]:.12f}")

    # Save CSV
    if args.csv:
        headers = ['Picard', 'Euler', 'RK4', 'Adams', 'solve_ivp', 'Analytical']
        datasets = [y_picard, y_euler, y_rk4, y_adams, y_solve_ivp, y_an]
        save_to_csv(args.csv, x, datasets, headers)
        print(f"Saved numeric results to {args.csv}")

    # Plot and save
    plot_all(x, y_picard, y_euler, y_rk4, y_adams, y_solve_ivp, y_an, show=not args.no_show, save_path=args.save)

if __name__ == '__main__':
    main()