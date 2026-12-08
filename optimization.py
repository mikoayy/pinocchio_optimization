import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

np.set_printoptions(precision=4, suppress=True)
x0 = np.array([2.0, -1.5])


def report(title, res):
    print(f"\n=== {title}")
    print(f"  x* = {res.x}, f(x*) = {res.fun:.6g}, iteracje = {res.nit}, "
          f"wywołania f = {res.nfev}, sukces = {res.success} ({res.message})")


def f_sq(x):
    return x[0] ** 2 + x[1] ** 2


report("1. f = x0^2 + x1^2", minimize(f_sq, x0, method="SLSQP"))


def f_sqrt(x):
    return np.sqrt(x[0] ** 2 + x[1] ** 2)


report("2. f = sqrt(x0^2 + x1^2)", minimize(f_sqrt, x0, method="SLSQP"))

bounds = [(1.0, 3.0), (-2.0, 2.0)]
report("3. f = x0^2 + x1^2, bounds x0 in [1, 3], x1 in [-2, 2]   (oczekiwane: (1, 0))",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds))

lin_eq = LinearConstraint([[1.0, 1.0]], lb=3.0, ub=3.0)
report("4. + x0 + x1 = 3   (oczekiwane: (1.5, 1.5))",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds, constraints=[lin_eq]))

lin_ineq = LinearConstraint([[1.0, -1.0]], lb=2.0, ub=np.inf)
report("5. + x0 - x1 >= 2   (oczekiwane: (1, -1))",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds, constraints=[lin_ineq]))

nonlin_eq = NonlinearConstraint(lambda x: x[0] * x[1], lb=2.0, ub=2.0)
report("6. + x0 * x1 = 2   (oczekiwane: (sqrt2, sqrt2))",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds, constraints=[nonlin_eq]))

nonlin_ineq = NonlinearConstraint(lambda x: (x[0] - 2) ** 2 + (x[1] - 2) ** 2, lb=-np.inf, ub=1.0)
report("7. + (x0-2)^2 + (x1-2)^2 <= 1   (oczekiwane: (2 - 1/sqrt2, 2 - 1/sqrt2) = (1.293, 1.293))",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds, constraints=[nonlin_ineq]))

dict_ineq = {"type": "ineq", "fun": lambda x: 1.0 - (x[0] - 2) ** 2 - (x[1] - 2) ** 2}
report("7b. jak 7, ograniczenie jako słownik",
       minimize(f_sq, x0, method="SLSQP", bounds=bounds, constraints=[dict_ineq]))
