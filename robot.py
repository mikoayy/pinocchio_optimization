import numpy as np
import pinocchio as pino


class Robot:
    def __init__(self, urdf_path, ee_frame_name=None):
        self.pino_model = pino.buildModelFromUrdf(urdf_path)
        self.data = self.pino_model.createData()

        if ee_frame_name is None:
            self.ee_frame_id = len(self.pino_model.frames) - 1
        else:
            self.ee_frame_id = self.pino_model.getFrameId(ee_frame_name)

        self.nq = self.pino_model.nq
        self.q_min = self.pino_model.lowerPositionLimit.copy()
        self.q_max = self.pino_model.upperPositionLimit.copy()

    def forward_kinematics(self, q):
        pino.forwardKinematics(self.pino_model, self.data, q)
        pino.updateFramePlacements(self.pino_model, self.data)
        return self.data.oMf[self.ee_frame_id].copy()

    def ee_position(self, q):
        return self.forward_kinematics(q).translation

    def jacobian(self, q):
        return pino.computeFrameJacobian(self.pino_model, self.data, q, self.ee_frame_id,
                                         pino.LOCAL_WORLD_ALIGNED)

    def forward_dynamics(self, q, dq, tau):
        return pino.aba(self.pino_model, self.data, q, dq, tau).copy()

    def inverse_dynamics(self, q, dq, ddq):
        return pino.rnea(self.pino_model, self.data, q, dq, ddq).copy()

    def inverse_kinematics(self, target, q0=None, eps=1e-4, max_iter=1000, dt=1e-1, damp=1e-12):
        q = pino.neutral(self.pino_model) if q0 is None else np.array(q0, dtype=float)
        position_only = not isinstance(target, pino.SE3)

        err = np.full(3 if position_only else 6, np.inf)
        for _ in range(max_iter):
            oMf = self.forward_kinematics(q)
            if position_only:
                err = oMf.translation - np.asarray(target)
                J = self.jacobian(q)[:3]
            else:
                fMd = oMf.actInv(target)
                err = pino.log(fMd).vector
                J = pino.computeFrameJacobian(self.pino_model, self.data, q, self.ee_frame_id,
                                              pino.LOCAL)
                J = -pino.Jlog6(fMd.inverse()) @ J
            if np.linalg.norm(err) < eps:
                return q, True, np.linalg.norm(err)
            v = -J.T @ np.linalg.solve(J @ J.T + damp * np.eye(J.shape[0]), err)
            q = pino.integrate(self.pino_model, q, v * dt)
            q = np.clip(q, self.q_min, self.q_max)
        return q, False, np.linalg.norm(err)
