import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

# Solution parameters
a = 0.2
b = 0.5
N = 100
h = (b - a) / N
x = np.linspace(a, b, N + 1)

# Initialize matrix and right-hand side
A = np.zeros((N + 1, N + 1))
b_vec = np.zeros(N + 1)

# Left boundary condition
A[0, 0] = 1
b_vec[0] = 2

# Interior points
for i in range(1, N):
    A[i, i - 1] = 1 + h
    A[i, i] = -2 - h**2 / x[i]
    A[i, i + 1] = 1 - h
    b_vec[i] = 3 * h**2

# Right boundary condition
A[N, N - 2] = -1
A[N, N - 1] = 4
A[N, N] = h - 3
b_vec[N] = 2 * h

# Solve the system
y_fd = np.linalg.solve(A, b_vec)

# Visualization
plt.figure(figsize=(10, 6))
plt.plot(x, y_fd, 'b-', linewidth=2, label='Finite Difference Solution')
plt.xlabel('x')
plt.ylabel('y(x)')
plt.title(r"Subtask 1: Finite Difference Method\n$y'' - 2y' - \frac{y}{x} = 3$")
plt.grid(True)
plt.legend()
plt.show()


# For verification: solution using solve_bvp
def ode(x, y):
    return np.vstack((y[1], 2*y[1] + y[0]/x + 3))

def bc(ya, yb):
    return np.array([ya[0] - 2, 0.5*yb[0] - yb[1] - 1])

x_mesh = np.linspace(a, b, 100)
y_guess = np.zeros((2, x_mesh.size))

sol = solve_bvp(ode, bc, x_mesh, y_guess)

# Comparison of solutions: our method and SciPy
plt.figure(figsize=(10, 6))
plt.plot(x, y_fd, 'b-', linewidth=2, label='Finite Difference')
plt.plot(sol.x, sol.y[0], 'r--', linewidth=2, label='SciPy solve_bvp')
plt.xlabel('x')
plt.ylabel('y(x)')
plt.title('Comparison of solutions: our method and SciPy')
plt.grid(True)
plt.legend()
plt.show()

# Error computation
y_sol_interp = np.interp(x, sol.x, sol.y[0])
error = np.abs(y_fd - y_sol_interp)
print(f"Maximum error: {np.max(error):.6f}")