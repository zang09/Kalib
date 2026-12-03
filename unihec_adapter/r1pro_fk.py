"""R1 Pro 순기구학 (r1pro_sim.py 와 같은 조건: 베이스 고정, 몸통 리셋 자세 TORSO, 손가락 0): 링크 포즈를 torso_link4 좌표로."""
import os

import numpy as np
import yourdfpy

# the scene server's robot (robot_sim_r1pro.py --urdf default since 2026-12-01: BEHAVIOR's R1 Pro with the D405 wrist cameras);
# the earlier model: R1_URDF=/unihec/data/behavior/r1pro/urdf/r1pro.urdf
URDF = os.environ.get("R1_URDF", "/unihec/assets/urdf/r1pro_d405/r1pro_d405.urdf")
TORSO = [1.025, -1.45, -0.47, 0.0]
ARM = [f"left_arm_joint{i}" for i in range(1, 8)] + [f"right_arm_joint{i}" for i in range(1, 8)]


class R1ProFK:
    def __init__(self, urdf=URDF):
        self.u = yourdfpy.URDF.load(urdf, load_meshes=False, build_scene_graph=True)
        self.names = list(self.u.actuated_joint_names)
        lim = {j.name: j.limit for j in self.u.robot.joints}
        self.low = np.array([lim[n].lower for n in ARM]); self.high = np.array([lim[n].upper for n in ARM])

    def links(self, q14, frame="torso_link4"):
        cfg = {n: 0.0 for n in self.names}
        for k, v in enumerate(TORSO):
            cfg[f"torso_joint{k + 1}"] = v
        for n, v in zip(ARM, q14):
            cfg[n] = float(v)
        self.u.update_cfg(cfg)
        T0 = np.linalg.inv(self.u.get_transform(frame, "base_link"))
        return {l: T0 @ self.u.get_transform(l, "base_link") for l in self.u.link_map}

    def link_pose(self, q14, link, frame="torso_link4"):
        """one link's pose (the same convention as links)"""
        cfg = {n: 0.0 for n in self.names}
        for k, v in enumerate(TORSO):
            cfg[f"torso_joint{k + 1}"] = v
        for n, v in zip(ARM, q14):
            cfg[n] = float(v)
        self.u.update_cfg(cfg)
        return np.linalg.inv(self.u.get_transform(frame, "base_link")) @ self.u.get_transform(link, "base_link")

    def ik(self, T, q14, idx, link, iters=30):
        """damped least squares on one arm's joints idx (numerical Jacobian) to the pose T of link; (q, converged)"""
        from scipy.spatial.transform import Rotation as Rot

        def err(Tg):
            return np.r_[T[:3, 3] - Tg[:3, 3], Rot.from_matrix(T[:3, :3] @ Tg[:3, :3].T).as_rotvec()]
        q = np.array(q14, np.float64)
        for _ in range(iters):
            Tg = self.link_pose(q, link)
            e = err(Tg)
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 5e-4:
                return q, True
            J = np.zeros((6, len(idx)))
            for k, j in enumerate(idx):
                qq = q.copy(); qq[j] += 1e-6
                J[:, k] = (e - err(self.link_pose(qq, link))) / 1e-6
            q[idx] += J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e)
        return q, False
