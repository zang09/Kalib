"""R1 Pro 순기구학 (r1pro_sim.py 와 같은 조건: 베이스 고정, 몸통 리셋 자세 TORSO, 손가락 0): 링크 포즈를 torso_link4 좌표로."""
import numpy as np
import yourdfpy

URDF = "/unihec/data/behavior/r1pro/urdf/r1pro.urdf"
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
