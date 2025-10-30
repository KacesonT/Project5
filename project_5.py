import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 unused import

def lorenz(x, y, z, s=10, r=28, b=2.667):
    """
    Lorenz system differential equations.
    """
    x_dot = s * (y - x)
    y_dot = r * x - y - x * z
    z_dot = x * y - b * z
    return x_dot, y_dot, z_dot

def simulate_lorenz(r, dt=0.01, num_steps=10000):
    """
    Simulate the Lorenz system for a given r value.
    """
    xs = np.empty(num_steps + 1)
    ys = np.empty(num_steps + 1)
    zs = np.empty(num_steps + 1)

    # Initial conditions
    xs[0], ys[0], zs[0] = (0., 1., 1.05)

    for i in range(num_steps):
        x_dot, y_dot, z_dot = lorenz(xs[i], ys[i], zs[i], r=r)
        xs[i + 1] = xs[i] + (x_dot * dt)
        ys[i + 1] = ys[i] + (y_dot * dt)
        zs[i + 1] = zs[i] + (z_dot * dt)

    return xs, ys, zs

def plot_results(r, xs, ys, zs, dt=0.01):
    """
    Plot 3D trajectory and time series for given Lorenz simulation.
    """
    t = np.linspace(0, len(xs) * dt, len(xs))

    # 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(221, projection='3d')
    ax.plot(xs, ys, zs, lw=0.5)
    ax.set_title(f"Lorenz Attractor (r={r})")
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")

    # X vs t
    ax2 = fig.add_subplot(222)
    ax2.plot(t, xs, color="red")
    ax2.set_title("X vs Time")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("X")

    # Y vs t
    ax3 = fig.add_subplot(223)
    ax3.plot(t, ys, color="green")
    ax3.set_title("Y vs Time")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Y")

    # Z vs t
    ax4 = fig.add_subplot(224)
    ax4.plot(t, zs, color="blue")
    ax4.set_title("Z vs Time")
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Z")

    plt.tight_layout()
    plt.show()

# Run for three different r values
r_values = [3, 10, 40]
for r in r_values:
    xs, ys, zs = simulate_lorenz(r)
    plot_results(r, xs, ys, zs)
