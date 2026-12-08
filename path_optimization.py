import numpy as np
from scipy.optimize import minimize

N = 20
start = np.array([0., 0.])
goal = np.array([10., 0.])
obstacles = [(np.array([2.5, 0.3]), 1.0),
             (np.array([5.5, -0.6]), 1.6),
             (np.array([8.0, 0.8]), 0.7)]


def path(x):
    return np.vstack([start, x.reshape(N - 1, 2), goal])


def length(x):
    return np.sum(np.linalg.norm(np.diff(path(x), axis=0), axis=1))


def cost(x):
    return np.sum(np.diff(path(x), axis=0) ** 2)


def no_collision(x):
    P = path(x)
    t = np.linspace(0, 1, 5)[:, None, None]
    pts = ((1 - t) * P[:-1] + t * P[1:]).reshape(-1, 2)
    return np.concatenate([np.sum((pts - c) ** 2, axis=1) - r ** 2 for c, r in obstacles])


s = np.linspace(0, 1, N + 1)[1:-1, None]
x0 = (start + s * (goal - start) + np.array([0, 1]) * 0.5 * np.sin(np.pi * s)).ravel()

res = minimize(cost, x0, method="SLSQP",
               constraints=[{"type": "ineq", "fun": no_collision}],
               options={"maxiter": 500})

print(res.success, res.message)
print("długość ścieżki:", length(res.x), "(prosta:", np.linalg.norm(goal - start), ")")
print("min. zapas od przeszkód:", no_collision(res.x).min())

try:
    import matplotlib.pyplot as plt
    for c, r in obstacles:
        plt.gca().add_patch(plt.Circle(c, r, color="r", alpha=0.4))
    plt.plot(*path(x0).T, "o--", color="gray", label="start")
    plt.plot(*path(res.x).T, "o-", label="wynik")
    plt.axis("equal")
    plt.legend()
    plt.show()
except ImportError:
    pass
