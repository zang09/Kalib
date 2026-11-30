"""Kalib eye-in-hand, 논문(arXiv 2408.10562 v2) Sec. III-D·IV-A1 을 따른 재구현용 시퀀스 (Panda 벤치 장면 s 의 손목 카메라).

논문에서 따른 것:
- 기준점: 로봇 베이스 껍데기와 베이스 x 축의 교점 P_ref^B = (x_ref, 0, 0) (x_ref = link0 visual 메쉬, +x 광선, z = 2 mm 에서 0.0713 m).
- 동작 (IV-A1): "end-effector moves towards one random direction for 1 s and then switches to another, repeating this
  cycle 10 times", 30 Hz -> 10 구간 x 30 프레임 = 300 프레임. 카메라를 베이스로 향한 채 시작, 기준점이 계속 보이게 (III-D).
  손 방향은 고정 (위치만 움직임; 논문은 회전 범위를 밝히지 않음), 속도 --speed m/s (논문 미기재).
- PnP 는 run_kalib.py --paper-eih 에서 SQPnP, 정제·RANSAC 없음, 모든 프레임 한 창 (III-C).
논문이 밝히지 않아 정한 것: 속도 0.15 m/s, 시작점 주변 ±--box m 안, 방향 무작위(거부 표본: IK 실패·관절 한계·자기/테이블 충돌·
기준점 가림/화면 밖·팔이 렌즈 앞을 가림이면 다른 방향), 카메라는 벤치 손목 카메라(1280x720, 벤치 K; 논문은 1920x1080, FOV 60).
자기 충돌: SAPIEN(PhysX) 접촉 (같은 URDF 의 collision 형상, 인접 링크·손(link7 + 그리퍼·카메라 브래킷) 내부 쌍 제외, 테이블 = z 0 바닥, 침투 > 2 mm).
IK: SAPIEN 의 Pinocchio 모델 (손 = panda_link8 의 목표 자세). 엔코더 오프셋 --q-offset-deg (기본 0).
출력 형식은 make_sequence_eih.py 와 같음 (OUT/wrist/...).
"""
import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import make_sequence
from make_sequence import HOME, links, post, project
from make_sequence_eih import HIGH, LOW, URDF, urdf_fixed, x_ref_of

GRIP = ("robotiq", "wrist_cam", "zed", "tcp")


class Collision:
    """SAPIEN 접촉으로 자기·테이블 충돌 검사"""

    def __init__(self, urdf):
        import sapien.core as sapien
        self.sapien = sapien
        self.engine = sapien.Engine()
        self.scene = self.engine.create_scene()
        self.scene.set_timestep(1e-4)
        self.scene.add_ground(altitude=0.0)
        ld = self.scene.create_urdf_loader(); ld.fix_root_link = True
        self.robot = ld.load(urdf)
        self.links = self.robot.get_links()
        self.idx8 = [l.get_name() for l in self.links].index("panda_link8")
        self.pm = self.robot.create_pinocchio_model()
        adj = set()
        for j in self.robot.get_joints():
            if j.get_parent_link() is not None:
                adj.add(frozenset((j.get_parent_link().get_name(), j.get_child_link().get_name())))
        self.adj = adj

    def full(self, q7):
        q = np.zeros(self.robot.dof); q[:7] = q7
        return q

    def collides(self, q7, pen=0.002):
        self.robot.set_qpos(self.full(q7)); self.robot.set_qvel(np.zeros(self.robot.dof))
        self.scene.step()
        for c in self.scene.get_contacts():
            a, b = c.actor0.get_name(), c.actor1.get_name()
            if min((p.separation for p in c.points), default=1) > -pen:
                continue
            if frozenset((a, b)) in self.adj:
                continue
            hand = lambda n: n == "panda_link7" or n.startswith(GRIP)   # noqa: E731  손에 고정된 한 덩어리 (내부 접촉 무시)
            if hand(a) and hand(b):
                continue
            if {a, b} & {"panda_link0"} and {a, b} & {"ground", ""}:
                continue
            return True
        return False

    def links_of(self, q7):
        """로컬 FK (장면 서버 /links 와 같은 URDF; 홈 자세에서 차 0 확인)"""
        self.robot.set_qpos(self.full(np.asarray(q7)[:7]))
        return {l.get_name(): l.get_pose().to_transformation_matrix() for l in self.links}

    def ik(self, T_target, q_init):
        P = self.sapien.Pose.from_transformation_matrix(T_target)
        mask = np.r_[np.ones(7), np.zeros(self.robot.dof - 7)].astype(int)
        q, ok, err = self.pm.compute_inverse_kinematics(self.idx8, P, initial_qpos=self.full(q_init), active_qmask=mask,
                                                        max_iterations=200)
        return np.asarray(q)[:7], bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=__import__("os").environ.get("KALIB_SIM_URL", "http://127.0.0.1:8774"))
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--wrist-K", default="769.73,769.28,647.09,344.68")
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seg-seconds", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=0.15, help="손 이동 속도 m/s (논문 미기재)")
    ap.add_argument("--box", type=float, default=0.3, help="시작 위치 주변 각 축 ± m")
    ap.add_argument("--margin", type=float, default=100)
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--q-offset-deg", type=float, default=0.0)
    ap.add_argument("--q-offset-joints", default="1,2,3,4,5")
    ap.add_argument("--ref-z", type=float, default=0.0, help="기준점 높이 (베이스 x 축 위, m)")
    ap.add_argument("--ref-surface", action="store_true",
                    help="시작 프레임에서 (x_ref, 0, ref_z) 투영 화소의 렌더 깊이를 되투영한 실제 표면 점을 기준점으로")
    ap.add_argument("--check-every", type=int, default=5, help="후보 구간의 렌더 가림 검사 간격 (프레임; 이전 판은 구간 중간·끝만)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    make_sequence.URL = a.url

    out = a.out / "wrist"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    sid = 3 * a.scene
    import urllib.request
    sc = json.loads(urllib.request.urlopen(f"{a.url}/scene?id={sid}", timeout=60).read())
    W, H = sc["width"], sc["height"]
    fx, fy, cx, cy = (float(v) for v in a.wrist_K.split(","))
    KW = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    HAND, X = urdf_fixed(URDF, "panda_joint8"), urdf_fixed(URDF, "zed_left_optical_frame_joint")
    P_ref = np.array([x_ref_of(URDF, a.ref_z), 0.0, a.ref_z])     # 그 높이에서 베이스 껍데기와 x 축 평행선의 교점
    J = [int(x) for x in a.q_offset_joints.split(",")]
    dq = np.deg2rad(np.random.default_rng([a.seed, a.scene, 13]).uniform(-a.q_offset_deg, a.q_offset_deg, len(J)))
    col = Collision(URDF)
    make_sequence.LOCAL_FK = col.links_of

    def shown(q):
        q = np.array(q, np.float64); q[J] += dq
        return q

    def geo(q):
        L = links(shown(q))
        Tbh = L["panda_link7"] @ HAND
        Tbc = Tbh @ X
        uv, z = project(KW, np.linalg.inv(Tbc), P_ref)
        return L, Tbh, Tbc, uv, z

    def ok_fk(q):
        if np.any(q < LOW + 0.02) or np.any(q > HIGH - 0.02):
            return False
        L, _, _, uv, z = geo(q)
        if not (0.25 <= z <= 1.3 and a.margin <= uv[0] <= W - a.margin and a.margin <= uv[1] <= H - a.margin):
            return False
        return not col.collides(shown(q))

    def shoot(q):
        _, _, Tbc, uv, z = geo(q)
        r = post("render", {"scene": sid, "q": [float(v) for v in shown(q)], "w2c": np.linalg.inv(Tbc).tolist(),
                            "K": KW.tolist(), "depth": True})
        d = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["depth"])))).astype(np.float64) / 1000
        m = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127
        return r, d, m, uv, z

    G = ndimage.binary_dilation(shoot(HOME)[2], iterations=15)    # 손에 고정된 그리퍼의 화면 영역 (상수)

    def visible(q, tol=0.03, max_near=0.01):
        r, d, m, uv, z = shoot(q)
        u, v = int(round(uv[0])), int(round(uv[1]))
        patch = d[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
        near = float(np.mean((d > 0) & (d < 0.3) & ~G))
        return bool(np.any(np.abs(patch - z) < tol) and not G[v, u] and near < max_near), r, near

    t0 = time.time()
    rng = np.random.default_rng([a.seed, a.scene, 31])
    # 시작: 카메라가 베이스를 향한 자세 (무작위 표본 중 기준점이 깊이 0.4~0.9 m, 화면 중앙 쪽, 충돌 없음, 렌더로 보임)
    start = None
    for q in rng.uniform(LOW, HIGH, (a.samples, 7)):
        _, _, _, uv, z = geo(q)
        if not (0.4 <= z <= 0.9 and abs(uv[0] - W / 2) < W / 4 and abs(uv[1] - H / 2) < H / 4):
            continue
        if ok_fk(q) and visible(q)[0]:
            if a.ref_surface:                         # 되투영 화소가 로봇(베이스) 위여야 (아니면 테이블 점) -> 다음 후보
                _, _, m0, uv0, _ = shoot(q)
                if not m0[int(round(uv0[1])), int(round(uv0[0]))]:
                    continue
            start = q
            break
    assert start is not None, "시작 자세 없음"
    if a.ref_surface:                                 # 실제 표면 점: 시작 프레임 깊이 되투영 (손목 카메라에 보이는 베이스 앞면)
        _, d0, m0, uv0, _ = shoot(start)
        u0, v0 = int(round(uv0[0])), int(round(uv0[1]))
        pc = d0[v0, u0] * np.linalg.inv(KW) @ np.array([u0, v0, 1.0])
        P_ref = (geo(start)[2] @ np.append(pc, 1))[:3]
        print(f"surface reference point (base) {np.round(P_ref, 4).tolist()} at px ({u0},{v0}), robot mask {bool(m0[v0, u0])}", flush=True)
        assert m0[v0, u0], "되투영 점이 로봇(베이스) 위가 아님"
        assert visible(start)[0]
    T0h = geo(start)[1]
    R0, p0 = T0h[:3, :3], T0h[:3, 3]
    n = int(round(a.fps * a.seg_seconds))
    step = a.speed / a.fps
    qs, q, p = [start], start, p0.copy()
    seg_log = []
    speeds = sorted({a.speed} | {v for v in (0.3, 0.2, 0.12) if v < a.speed}, reverse=True)   # 안 되면 느리게 (EtH 와 같은 규칙)
    for sgi in range(a.segments):
        done = False
        for v in speeds:
            step = v / a.fps
            for tries in range(150):
                d = rng.normal(size=3); d /= np.linalg.norm(d)
                pe = p + d * step * n
                if np.any(np.abs(pe - p0) > a.box):
                    continue
                seg, qq, good = [], q, True
                for f in range(1, n + 1):
                    T = np.eye(4); T[:3, :3] = R0; T[:3, 3] = p + d * step * f
                    qn, okk = col.ik(T, qq)
                    Tn = geo(qn)[1]
                    if not okk or np.linalg.norm(Tn[:3, 3] - T[:3, 3]) > 1e-3 or np.abs(qn - qq).max() > 0.1 or not ok_fk(qn):
                        good = False
                        break
                    seg.append(qn); qq = qn
                if good and all(visible(seg[k])[0] for k in range(a.check_every - 1, n, a.check_every)):
                    qs += seg; q = seg[-1]; p = pe; done = True
                    seg_log.append(dict(direction=d.tolist(), speed=v, tries=tries + 1))
                    break
            if done:
                break
        if not done:
            raise SystemExit(f"구간 {sgi}: 가능한 방향 없음")
        print(f"segment {sgi}: v {seg_log[-1]['speed']} dir {np.round(d, 2).tolist()} ({seg_log[-1]['tries']} tries)", flush=True)
    t1 = time.time()

    T_ch = np.linalg.inv(X)
    tracks, vis, nears = [], [], []
    for f, q in enumerate(qs):
        Lq = links(q)
        P_h = (np.linalg.inv(Lq["panda_link7"] @ HAND) @ np.append(P_ref, 1))[:3]
        _, _, _, uv, _ = geo(q)
        v, r, nr = visible(q)
        vis.append(v); nears.append(nr)
        Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB").save(out / "frames" / f"{f:06d}.png")
        kp = dict(location=P_h.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist())
        kps = [dict(name=f"dummy{i}", **kp) for i in range(8)] + [dict(name="base_ref_point", **kp)]
        tracks.append(uv.tolist())
        obj = {"class": "panda", "visibility": int(v), "location": uv.tolist(), "camera_intrinsics": KW.tolist(),
               "local_to_world_matrix": T_ch.tolist(), "keypoints": kps, "eef_pos": [P_h.tolist()],
               "joint_positions": [float(x) for x in q] + [0.0], "cartesian_position": [P_h.tolist()]}
        (out / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
    tr = np.asarray(tracks)
    Ph = np.array([json.loads((out / "frames" / f"{f:06d}.json").read_text())["objects"][0]["keypoints"][8]["location"]
                   for f in range(len(qs))])
    meta = dict(mode="eye_in_hand_paper", bench_scene=a.scene, server_scene=sid, frames=len(qs), seed=a.seed, P_ref_base=P_ref.tolist(),
                hand="panda_link8", X_true=X.tolist(), w2c=T_ch.tolist(), K=KW.tolist(), width=W, height=H, dq_deg=np.degrees(dq).tolist(),
                speed=a.speed, segments=seg_log, visible_frac=float(np.mean(vis)), near_clutter_max=float(np.max(nears)),
                hand_points_extent_m=(Ph.max(0) - Ph.min(0)).tolist(), search_seconds=t1 - t0, render_seconds=time.time() - t1,
                track_px_extent=(tr.max(0) - tr.min(0)).tolist())
    (out / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: P_ref by FK(q+dq) + true wrist camera, frame 0"}))
    print(f"wrist: {len(qs)} frames, visible {np.mean(vis):.2f}, hand-frame extent m {np.round(meta['hand_points_extent_m'], 3).tolist()}, "
          f"px extent {np.round(meta['track_px_extent']).tolist()}, search {t1 - t0:.0f} s, render {time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
