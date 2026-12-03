"""R1 Pro 링크별 visual 메쉬 (각 링크 좌표, 광선 BVH 캐시): 자세 q 에서 광선 가림 검사 (torso_link4 좌표)."""
import numpy as np
import yourdfpy

from r1pro_fk import ARM, TORSO, URDF


class R1ProMesh:
    def __init__(self, urdf=URDF):
        self.u = yourdfpy.URDF.load(urdf, build_scene_graph=True, load_meshes=True)
        self.names = list(self.u.actuated_joint_names)
        self.cfg(np.zeros(14))
        g = self.u.scene.graph
        self.parts = []                                   # (link, 링크 좌표 메쉬)
        for node in g.nodes_geometry:
            link = g.transforms.parents[node]
            T, gn = g[node]
            m = self.u.scene.geometry[gn].copy().apply_transform(np.linalg.inv(self.u.get_transform(link, "base_link")) @ T)
            self.parts.append((link, m))

    def cfg(self, q14):
        c = {n: 0.0 for n in self.names}
        for k, v in enumerate(TORSO):
            c[f"torso_joint{k + 1}"] = v
        for n, v in zip(ARM, q14):
            c[n] = float(v)
        self.u.update_cfg(c)

    def first_hit(self, L, origin, target, skip=()):
        """L: 링크 포즈 (torso_link4 좌표, R1ProFK.links); origin -> target 광선의 첫 교차 거리, 광선 길이"""
        return self.hit(L, origin, target, skip)[:2]

    def hit(self, L, origin, target, skip=()):
        """the same, and the link first hit: (distance, ray length, link)"""
        d = target - origin
        n = np.linalg.norm(d); d = d / n
        best, who = np.inf, None
        for link, m in self.parts:
            if link in skip:
                continue
            Ti = np.linalg.inv(L[link])
            o = Ti[:3, :3] @ origin + Ti[:3, 3]; dd = Ti[:3, :3] @ d
            lo, hi = m.bounds                              # AABB 먼저
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - o) / dd, (hi - o) / dd
            tn, tf = np.nanmax(np.minimum(t1, t2)), np.nanmin(np.maximum(t1, t2))
            if tf < max(tn, 0) or tn > min(best, n + 0.1):
                continue
            loc, _, _ = m.ray.intersects_location([o], [dd])
            if len(loc):
                h = float(np.min(np.linalg.norm(loc - o, axis=1)))
                if h < best:
                    best, who = h, link
        return best, float(n), who
