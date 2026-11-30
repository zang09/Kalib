"""Kalib eye-in-hand 입력 시퀀스: Panda 벤치 장면 s 의 손목 카메라 (bench_franka_joint.py 와 같은 정의).

Kalib 논문 Sec. III-D (코드에는 EiH 경로 없음): 로봇 베이스 껍데기와 베이스 x 축의 교점 P_ref^B = (x_ref, 0, 0) 를 추적,
프레임마다 P^E_i = T^EB_i P_ref^B (손 좌표) 와 그 2D 추적점으로 PnP -> T^CE (손 -> 카메라).
- 손 E = panda_link8 (= link7 @ HAND, HAND = urdf panda_joint8), 참 장착 X = urdf zed_left_optical_frame_joint (CAD = 참값).
  카메라 T_base_cam = links(q)[panda_link7] @ HAND @ X, 내부 KW, 렌더는 POST /render {scene, q, w2c=inv(T_base_cam), K=KW}.
- x_ref: link0 visual 메쉬에서 원점 -> +x 광선이 껍데기와 만나는 점 (z = 0.002 m, z = 0 은 바닥면이라 스침) -> (0.0713, 0, 0).
- Kalib json 에 그대로 넣기: keypoint location = 손 좌표의 P_ref, local_to_world_matrix(참) = inv(X) (카메라 <- 손).
  그러면 Kalib 의 PnP 결과가 곧 T^CE, run_kalib.py 의 오차가 장착 오차 (centre = 손 좌표의 카메라 위치).
- 궤적: 무작위 관절 표본 중 P_ref 가 화면 안(여유 --margin)·깊이 0.25~1.3 m·링크가 테이블 위인 자세에서 시작, 근처 waypoint 를
  코사인 보간. waypoint·구간 중간은 렌더로 확인: P_ref 가 깊이상 보이고 그리퍼 영역 밖, 팔 몸통이 0.3 m 안에서 화면을 1% 넘게
  가리지 않음. 매 프레임 같은 검사를 기록 (실패 프레임도 그대로 Kalib 에 줌; 자기 충돌 검사 없음).
- oracle click: 첫 프레임에서 참 카메라·참 자세로 P_ref 투영. 엔코더 오프셋 --q-offset-deg (기본 0).
"""
import argparse
import base64
import io
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from make_sequence import HOME, links, post, project

URDF = "/unihec/assets/urdf/panda_2f85/panda_2f85_nocam.urdf"   # no camera hardware on the hand, as the scene server renders (2026-11-29)
LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
ABOVE = ["panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_link8", "tcp",
         "robotiq_2f_85_left_pad", "robotiq_2f_85_right_pad", "zed_left_optical_frame"]


def urdf_fixed(path, joint):
    j = next(e for e in ET.parse(path).getroot().findall("joint") if e.get("name") == joint)
    o = j.find("origin")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
    T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def x_ref_of(urdf, z=0.002):
    import trimesh
    m = trimesh.load(str(Path(urdf).parent / "meshes/visual/link0.stl"), force="mesh")
    loc, _, _ = m.ray.intersects_location([[0, 0, max(z, 0.002)]], [[1, 0, 0]])
    return float(loc[:, 0].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=__import__("os").environ.get("KALIB_SIM_URL", "http://127.0.0.1:8774"))
    ap.add_argument("--scene", type=int, default=0, help="벤치 장면 s (손목 카메라는 서버 장면 3s 의 방에서 렌더)")
    ap.add_argument("--wrist-K", default="769.73,769.28,647.09,344.68")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--waypoints", type=int, default=5)
    ap.add_argument("--amp", type=float, default=0.3, help="waypoint 사이 관절 변화 (rad, ±)")
    ap.add_argument("--margin", type=float, default=150)
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--q-offset-deg", type=float, default=0.0)
    ap.add_argument("--q-offset-joints", default="1,2,3,4,5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import make_sequence
    make_sequence.URL = a.url

    out = a.out / "wrist"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    sid = 3 * a.scene
    sc = json.loads(__import__("urllib.request").request.urlopen(f"{a.url}/scene?id={sid}", timeout=60).read())
    W, H = sc["width"], sc["height"]
    fx, fy, cx, cy = (float(v) for v in a.wrist_K.split(","))
    KW = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    HAND, X = urdf_fixed(URDF, "panda_joint8"), urdf_fixed(URDF, "zed_left_optical_frame_joint")
    P_ref = np.array([x_ref_of(URDF), 0.0, 0.0])
    J = [int(x) for x in a.q_offset_joints.split(",")]
    dq = np.deg2rad(np.random.default_rng([a.seed, a.scene, 13]).uniform(-a.q_offset_deg, a.q_offset_deg, len(J)))

    def shown(q):
        q = np.array(q, np.float64); q[J] += dq
        return q

    def geo(q):                                   # 참 자세의 손·카메라 포즈, P_ref 의 카메라 투영
        L = links(shown(q))
        Tbh = L["panda_link7"] @ HAND
        Tbc = Tbh @ X
        uv, z = project(KW, np.linalg.inv(Tbc), P_ref)
        return L, Tbh, Tbc, uv, z

    def ok(q):
        L, _, Tbc, uv, z = geo(q)
        if not (0.25 <= z <= 1.3 and a.margin <= uv[0] <= W - a.margin and a.margin <= uv[1] <= H - a.margin):
            return False
        if any(L[n][2, 3] < 0.05 for n in ABOVE):
            return False
        far = [n for n in ABOVE[2:]]                 # 손 쪽이 베이스 몸통 안에 들어가지 않게
        return all(np.hypot(*L[n][:2, 3]) > 0.15 or L[n][2, 3] > 0.35 for n in far)

    def shoot(q):
        _, _, Tbc, uv, z = geo(q)
        r = post("render", {"scene": sid, "q": [float(v) for v in shown(q)], "w2c": np.linalg.inv(Tbc).tolist(),
                            "K": KW.tolist(), "depth": True})
        d = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["depth"])))).astype(np.float64) / 1000
        m = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127
        return r, d, m, uv, z

    # 손에 고정된 그리퍼가 손목 영상에서 차지하는 영역 G (홈 자세: 팔 몸통은 카메라 뒤) — 자세와 무관한 상수
    from scipy import ndimage
    G = ndimage.binary_dilation(shoot(HOME)[2], iterations=15)

    def visible(q, tol=0.03, max_near=0.01):     # 렌더 깊이로 가림 검사 + 팔 몸통이 카메라 바로 앞을 가리지 않음
        r, d, m, uv, z = shoot(q)
        u, v = int(round(uv[0])), int(round(uv[1]))
        patch = d[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
        near = float(np.mean((d > 0) & (d < 0.3) & ~G))
        return bool(np.any(np.abs(patch - z) < tol) and not G[v, u] and near < max_near), r, near

    t0 = time.time()
    rng = np.random.default_rng([a.seed, a.scene, 21])
    cands = [q for q in rng.uniform(LOW, HIGH, (a.samples, 7)) if ok(q)]
    print(f"{len(cands)} / {a.samples} random poses see P_ref (FK) ({time.time() - t0:.0f} s)", flush=True)
    rng.shuffle(cands)
    start = next(q for q in cands if visible(q)[0])
    wps, tries = [start], 0
    while len(wps) < a.waypoints:
        tries += 1
        assert tries < 20000, "waypoint 를 못 찾음"
        q = np.clip(wps[-1] + rng.uniform(-a.amp, a.amp, 7), LOW, HIGH)
        if all(ok(wps[-1] + s * (q - wps[-1])) for s in (0.2, 0.4, 0.6, 0.8, 1.0)) and all(visible(wps[-1] + s * (q - wps[-1]))[0] for s in (0.5, 1.0)):
            wps.append(q)
    seg = len(wps) - 1
    qs = []
    for f in range(a.frames):
        s = f / (a.frames - 1) * seg
        k = min(int(s), seg - 1)
        t = 0.5 - 0.5 * np.cos(np.pi * (s - k))
        qs.append(wps[k] + t * (wps[k + 1] - wps[k]))
    t1 = time.time()

    T_ch = np.linalg.inv(X)                       # 참 T^CE (카메라 <- 손)
    tracks, vis, nears = [], [], []
    for f, q in enumerate(qs):
        Lq = links(q)                             # 방법의 FK (q)
        P_h = (np.linalg.inv(Lq["panda_link7"] @ HAND) @ np.append(P_ref, 1))[:3]
        _, _, Tbc, uv, z = geo(q)
        v, r, nr = visible(q)
        vis.append(v); nears.append(nr)
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB"))
        Image.fromarray(img).save(out / "frames" / f"{f:06d}.png")
        kps = [dict(name=f"dummy{i}", location=P_h.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist())
               for i in range(8)]
        kps.append(dict(name="base_ref_point", location=P_h.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist()))
        tracks.append(uv.tolist())
        obj = {"class": "panda", "visibility": int(v), "location": uv.tolist(), "camera_intrinsics": KW.tolist(),
               "local_to_world_matrix": T_ch.tolist(), "keypoints": kps, "eef_pos": [P_h.tolist()],
               "joint_positions": [float(x) for x in q] + [0.0], "cartesian_position": [P_h.tolist()]}
        (out / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
    tr = np.asarray(tracks)
    meta = dict(mode="eye_in_hand", bench_scene=a.scene, server_scene=sid, frames=a.frames, seed=a.seed, P_ref_base=P_ref.tolist(),
                hand="panda_link8", X_true=X.tolist(), w2c=T_ch.tolist(), K=KW.tolist(), width=W, height=H,
                dq_deg=np.degrees(dq).tolist(), waypoints=[w.tolist() for w in wps], visible_frac=float(np.mean(vis)), near_clutter_max=float(np.max(nears)),
                search_seconds=t1 - t0, render_seconds=time.time() - t1, track_px_extent=(tr.max(0) - tr.min(0)).tolist())
    (out / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: P_ref by FK(q+dq) + true wrist camera, frame 0"}))
    print(f"wrist: {a.frames} frames, P_ref {np.round(P_ref, 4).tolist()}, click {np.round(tracks[0], 1).tolist()}, "
          f"visible {np.mean(vis):.2f}, extent px {np.round(meta['track_px_extent']).tolist()}, "
          f"search {t1 - t0:.0f} s, render {time.time() - t1:.0f} s")


if __name__ == "__main__":
    main()
