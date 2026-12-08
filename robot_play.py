import numpy as np
import pinocchio as pino

from robot import Robot

np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)

urdf_path = "iiwa_cup.urdf"
bot = Robot(urdf_path)
print(f"nq = {bot.nq}, końcówka = {bot.pino_model.frames[bot.ee_frame_id].name}")


def random_q():
    return rng.uniform(bot.q_min, bot.q_max)


q0 = np.zeros(bot.nq)
print("\n[FK] q = 0 (robot wyprostowany):")
print(bot.forward_kinematics(q0))

q = random_q()
J = bot.jacobian(q)
h = 1e-6
J_num = np.zeros((3, bot.nq))
for i in range(bot.nq):
    dq = np.zeros(bot.nq)
    dq[i] = h
    J_num[:, i] = (bot.ee_position(q + dq) - bot.ee_position(q - dq)) / (2 * h)
print(f"\n[Jakobian] max |J_lin - J_num| = {np.abs(J[:3] - J_num).max():.2e}")

q, dq, tau = random_q(), rng.normal(size=bot.nq), rng.normal(size=bot.nq) * 10
ddq = bot.forward_dynamics(q, dq, tau)
tau_back = bot.inverse_dynamics(q, dq, ddq)
print(f"[Dynamika] max |tau - rnea(aba(tau))| = {np.abs(tau - tau_back).max():.2e}")

print(f"[Dynamika] tau grawitacyjne dla q = 0: {bot.inverse_dynamics(q0, np.zeros(7), np.zeros(7))}")

print("\n[IK] cele wygenerowane z FK losowych konfiguracji (wiemy, że są osiągalne):")
for k in range(4):
    target = bot.forward_kinematics(random_q())
    q_sol, ok, err = bot.inverse_kinematics(target, q0=np.zeros(bot.nq))
    reached = bot.forward_kinematics(q_sol)
    print(f"  cel {k}: p = {target.translation}, sukces = {ok}, |err| = {err:.1e}, "
          f"błąd pozycji = {np.linalg.norm(reached.translation - target.translation):.1e} m")

print("\n[IK] sama pozycja, kubek w kuli z trajectory_play.py:")
q_sol, ok, err = bot.inverse_kinematics(np.array([0.5, 0.5, 0.5]), q0=np.zeros(bot.nq))
print(f"  q = {q_sol}, sukces = {ok}, p = {bot.ee_position(q_sol)}")
