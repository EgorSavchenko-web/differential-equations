import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
import sympy as sp


# Exact numerical solution using SciPy's solve_bvp
def exact_solution():
    def ode(x, y):
        # Convert second-order ODE y'' + 3 y' + y = 1 to first-order system
        return np.vstack([y[1], 1 - 3 * y[1] - y[0]])

    def bc(ya, yb):
        # Boundary conditions: y(0) = 0, y(1) = 1
        return np.array([ya[0], yb[0] - 1])

    x = np.linspace(0, 1, 100)
    y_initial = np.zeros((2, x.size))
    y_initial[0] = x  # initial guess that satisfies boundary values at endpoints

    sol = solve_bvp(ode, bc, x, y_initial)
    x_plot = np.linspace(0, 1, 300)
    return x_plot, sol.sol(x_plot)[0]


# Collocation method
def collocation_method(n_collocation_points=3):
    x = sp.Symbol('x')

    # Basis functions that satisfy homogeneous boundary conditions (zero at x=0 and x=1)
    basis_funcs = [x * (1 - x) * x ** i for i in range(n_collocation_points)]

    # Approximate solution structured to satisfy the non-homogeneous BCs: y(0)=0, y(1)=1
    coeffs = sp.symbols(f'c0:{n_collocation_points}')
    y_approx = x + sum(c * phi for c, phi in zip(coeffs, basis_funcs))

    # Derivatives
    y_prime = y_approx.diff(x)
    y_double_prime = y_prime.diff(x)

    # Differential equation residual: y'' + 3 y' + y - 1 = 0
    equation = y_double_prime + 3 * y_prime + y_approx - 1

    # Collocation points (evenly spaced inside the interval (0,1))
    collocation_points = np.linspace(0.1, 0.9, n_collocation_points)

    # Build system of algebraic equations: enforce residual = 0 at collocation points
    equations = []
    for point in collocation_points:
        equations.append(sp.simplify(equation.subs(x, point)))

    # Solve algebraic system for coefficients
    solution = sp.solve(equations, coeffs)

    # Substitute coefficients back and return a numpy-callable function if successful
    if solution:
        y_solved = y_approx.subs(solution)
        y_func = sp.lambdify(x, y_solved, 'numpy')
        return y_func
    return None


# Galerkin method
def galerkin_method(n_basis_funcs=2):
    x = sp.Symbol('x')

    # Basis functions (zero at x=0 and x=1)
    basis_funcs = [x * (1 - x) * x ** i for i in range(n_basis_funcs)]
    weight_funcs = basis_funcs.copy()  # In Galerkin, weights = basis functions

    # Approximate solution that already satisfies the boundary conditions
    coeffs = sp.symbols(f'c0:{n_basis_funcs}')
    y_approx = x + sum(c * phi for c, phi in zip(coeffs, basis_funcs))

    # Derivatives
    y_prime = y_approx.diff(x)
    y_double_prime = y_prime.diff(x)

    # Residual of the differential equation
    residual = y_double_prime + 3 * y_prime + y_approx - 1

    # Galerkin equations: integral over domain of residual * weight = 0
    equations = []
    for w in weight_funcs:
        integral_eq = sp.integrate(sp.simplify(residual * w), (x, 0, 1))
        equations.append(sp.simplify(integral_eq))

    # Solve for coefficients
    solution = sp.solve(equations, coeffs)

    # Substitute found coefficients and return a numpy-callable function
    if solution:
        y_solved = y_approx.subs(solution)
        y_func = sp.lambdify(x, y_solved, 'numpy')
        return y_func
    return None


# Collocation Function from paper solution
def additional_function_1(x):
    return x + x * (1 - x) * (0.349 + 0.874 * x - 0.957 * x ** 2 + 0.343 * x ** 3)

# Galerkin function from paper solution
def additional_function_2(x):
    return (43 / 18) * x - (25 / 18) * x ** 2


# Main plotting routine: compute and display all solutions and errors
def plot_all_solutions():
    x_plot, y_exact = exact_solution()

    # Compute approximate solutions using the methods
    y_collocation = collocation_method(3)
    y_galerkin = galerkin_method(2)

    # Prepare a dictionary of solutions (exact and approximations)
    solutions = {
        'Exact solution': y_exact,
        # Use raw strings for LaTeX text so backslashes are not interpreted by Python
        r'Additional function 1: $x + x(1-x)(0.349 + 0.874x - 0.957x^{2} + 0.343x^{3})$': additional_function_1(x_plot),
        r'Additional function 2: $\frac{43}{18}x - \frac{25}{18}x^{2}$': additional_function_2(x_plot)
    }

    # Add numerical-method solutions if they were computed successfully
    if y_collocation is not None:
        solutions['Collocation method'] = y_collocation(x_plot)

    if y_galerkin is not None:
        solutions['Galerkin method'] = y_galerkin(x_plot)

    # Plot all solutions
    plt.figure(figsize=(15, 10))

    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    linestyles = ['-', '--', '-.', ':', '-', '--']

    for (name, solution), color, linestyle in zip(solutions.items(), colors, linestyles):
        plt.plot(x_plot, solution, color=color, linestyle=linestyle, linewidth=3, label=name)

    plt.xlabel('x', fontsize=14)
    plt.ylabel('y(x)', fontsize=14)
    plt.title(r"Comparison of all solution methods: $y'' + 3y' + y = 1$, $y(0)=0$, $y(1)=1$", fontsize=16)
    plt.legend(bbox_to_anchor=(0, 1.02, 1, 0.2), loc="lower left",
               mode="expand", borderaxespad=0, ncol=2, fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1.1)

    plt.tight_layout()
    plt.show()

    # Print maximum absolute errors relative to the reference (exact) solution
    print("MAXIMUM ABSOLUTE ERRORS:")
    print("=" * 50)
    for name, solution in solutions.items():
        if name != 'Exact solution':
            error = np.max(np.abs(y_exact - solution))
            print(f"{name}: {error:.6f}")


# Run when executed as a script
if __name__ == "__main__":
    plot_all_solutions()