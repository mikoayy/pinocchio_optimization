from time import sleep

import numpy as np
from scipy.optimize import minimize

from robot import Robot

urdf_path = "iiwa_cup.urdf"
robot = Robot(urdf_path)
N = 20
center = np.array([0.5, 0.5, 0.5])
radius = 0.15


def upright_q(q1):
    return np.array([q1, 0.5, 0., -1.5, 0., np.pi / 2 - 2.0, np.pi / 2])


q_start = upright_q(-0.3)


def configs(x):
    return np.vstack([q_start, x.reshape(N, robot.nq)])


def positions(x):
    return np.array([robot.ee_position(q) for q in configs(x)])


def cost(x):
    return np.sum(np.diff(positions(x), axis=0) ** 2)


def upright(x):
    return np.concatenate([robot.forward_kinematics(q).rotation[:2, 2] for q in configs(x)[1:]])


def not_upside_down(x):
    return np.array([robot.forward_kinematics(q).rotation[2, 2] for q in configs(x)[1:]])


def in_sphere(x):
    d = positions(x)[-1] - center
    return radius ** 2 - d @ d


x0 = np.array([upright_q(q1) for q1 in np.linspace(-0.3, np.pi / 4, N + 1)[1:]]).ravel()

res = minimize(cost, x0, method="SLSQP",
               bounds=list(zip(np.tile(robot.q_min, N), np.tile(robot.q_max, N))),
               constraints=[{"type": "eq", "fun": upright},
                            {"type": "ineq", "fun": not_upside_down},
                            {"type": "ineq", "fun": in_sphere}],
               options={"maxiter": 300})

Q = configs(res.x)
P = positions(res.x)
print(res.success, res.message)
print("długość ścieżki kubka:", np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)),
      "(start:", np.sum(np.linalg.norm(np.diff(positions(x0), axis=0), axis=1)), ")")
print("najkrótsza możliwa (prosta do powierzchni kuli):",
      np.linalg.norm(P[0] - center) - radius)
print("max |składowa x,y osi kubka|:", np.abs(upright(res.x)).max())
print("odległość końca od środka kuli:", np.linalg.norm(P[-1] - center))

from environment import Environment
Tp = 1. / 240
env = Environment(urdf_path, Tp, Q[0], center.tolist(), radius)
while True:
    for qa, qb in zip(Q[:-1], Q[1:]):
        for a in np.linspace(0, 1, 30):
            env.reset_joints_state((1 - a) * qa + a * qb, np.zeros(robot.nq))
            env.simulation_step()
            sleep(Tp)
    sleep(1.)
