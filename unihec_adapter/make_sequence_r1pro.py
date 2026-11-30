"""Kalib 입력 시퀀스: Galaxea R1 Pro 장면 서버(tools/research/r1pro_sim.py, :8775) 의 카메라 하나.

- head (EtH, 기준 좌표 torso_link4): 추적점 = 한 그리퍼 몸체 점 ({side}_gripper_link 원점, Panda 의 body 점과 같은 역할).
  keypoint location = torso_link4 좌표의 그 점 (FK(q)), 참 w2c = 장면의 w2c (torso_link4 -> 카메라), K 720x720.
- left / right (EiH, Kalib 논문 Sec. III-D): 몸통에 고정된 기준점 P_ref (torso_link4 좌표, --ref) 를 손목 카메라로 추적,
  keypoint location = 그리퍼 좌표의 P_ref (inv(T_torso_gripper(q)) P_ref), 참 = 장면의 wrist_true (카메라 <- 그리퍼), KW 480x480.
- 엔코더 오프셋 없음: 서버 렌더는 offsets=False (q 그대로). 몸통은 서버와 같은 리셋 자세, 베이스 고정.
- 궤적: 무작위 팔 관절 표본 중 추적점이 화면 안(여유 --margin)·깊이 범위·메쉬 광선으로 안 가려진 자세에서 시작, 근처 waypoint 를
  코사인 보간 (waypoint·구간 중간 검사). 매 프레임 가림 여부 기록. 자기 충돌 검사 없음.
- oracle click: 첫 프레임에서 참 카메라·참 자세로 추적점 투영.
"""
import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from r1pro_fk import R1ProFK
from r1pro_scene import R1ProMesh

Q_REST = np.zeros(14); Q_REST[[0, 7]] = -1.2; Q_REST[[3, 10]] = -1.5


def ref_point(S, name):
    """몸통·베이스 껍데기 위 기준점 (torso_link4 좌표): base_x_h{h} = base_link 원점 위 h m 에서 +x 광선과 base_link 껍데기의
    교점 (논문의 '베이스 껍데기와 x 축의 교점'), t4_x_z{z} = torso_link4 의 같은 것"""
    kind, h = name.rsplit("_", 1)
    link, mesh_name = {"base_x": ("base_link", "base_link.obj"), "t4_x": ("torso_link4", "torso_link4.obj")}[kind]
    h = float(h[1:])
    m = next(mm for ln, mm in S.parts if ln == link)
    loc, _, _ = m.ray.intersects_location([[0, 0, h]], [[1, 0, 0]])
    p = loc[np.argmax(loc[:, 0])]
    return (np.linalg.inv(S.u.get_transform("torso_link4", "base_link")) @ S.u.get_transform(link, "base_link") @ np.append(p, 1))[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8775")
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--cam", required=True, choices=["head", "left", "right"])
    ap.add_argument("--point-side", default="left", help="head: 추적할 그리퍼 (left|right)")
    ap.add_argument("--ref", default="base_x_h0.20", help="EiH 기준점 (ref_point)")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--waypoints", type=int, default=5)
    ap.add_argument("--amp", type=float, default=0.4)
    ap.add_argument("--margin", type=float, default=60)
    ap.add_argument("--depth", default="0.2,2.0")
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    def post(path, body):
        r = urllib.request.Request(a.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=300).read())

    sc = json.loads(urllib.request.urlopen(f"{a.url}/scene?id={a.scene}", timeout=60).read())
    fk, S = R1ProFK(), R1ProMesh()
    eih = a.cam != "head"
    zmin, zmax = (float(v) for v in a.depth.split(","))
    if eih:
        K, N = np.asarray(sc["KW"]), sc["wrist_size"]
        T_cg = np.asarray(sc["wrist_true"][a.cam])            # 카메라 <- 그리퍼 (참)
        grip = f"{a.cam}_gripper_link"
        P_ref = ref_point(S, a.ref)
        cam_pose = lambda L: L[grip] @ np.linalg.inv(T_cg)    # noqa: E731  torso_link4 <- 카메라
        point = lambda L: P_ref                               # noqa: E731
        tol = 0.01
    else:
        K, N = np.asarray(sc["K"]), sc["width"]
        W = np.asarray(sc["w2c"])                             # torso_link4 -> 카메라 (참)
        grip = f"{a.point_side}_gripper_link"
        cam_pose = lambda L: np.linalg.inv(W)                 # noqa: E731
        point = lambda L: L[grip][:3, 3]                      # noqa: E731
        tol = 0.08                                            # 그리퍼 몸통 안의 점: 자기 껍데기까지는 허용

    def proj(q):
        L = fk.links(q)
        Tc = cam_pose(L)
        p = point(L)
        w = np.linalg.inv(Tc)
        c = w[:3, :3] @ p + w[:3, 3]
        return L, Tc, p, (K @ c)[:2] / c[2], c[2]

    def ok_fk(q):
        _, _, _, uv, z = proj(q)
        return zmin <= z <= zmax and a.margin <= uv[0] <= N - a.margin and a.margin <= uv[1] <= N - a.margin

    def unoccluded(q):
        L, Tc, p, _, _ = proj(q)
        h, d = S.first_hit(L, Tc[:3, 3], p)
        return h >= d - tol

    t0 = time.time()
    rng = np.random.default_rng([a.seed, a.scene, {"head": 1, "left": 2, "right": 3}[a.cam]])
    cands = [q for q in rng.uniform(fk.low, fk.high, (a.samples, 14)) if ok_fk(q)]
    print(f"{len(cands)} / {a.samples} random poses see the point (FK)", flush=True)
    start = next(q for q in cands if unoccluded(q))
    wps, tries = [start], 0
    while len(wps) < a.waypoints:
        tries += 1
        assert tries < 3000, "waypoint 를 못 찾음"
        q = np.clip(wps[-1] + rng.uniform(-a.amp, a.amp, 14), fk.low, fk.high)
        if all(ok_fk(wps[-1] + s * (q - wps[-1])) for s in (0.2, 0.4, 0.6, 0.8, 1.0)) and \
                all(unoccluded(wps[-1] + s * (q - wps[-1])) for s in (0.5, 1.0)):
            wps.append(q)
    seg = len(wps) - 1
    qs = []
    for f in range(a.frames):
        s = f / (a.frames - 1) * seg
        k = min(int(s), seg - 1)
        t = 0.5 - 0.5 * np.cos(np.pi * (s - k))
        qs.append(wps[k] + t * (wps[k + 1] - wps[k]))
    t1 = time.time()

    out = a.out / a.cam
    (out / "frames").mkdir(parents=True, exist_ok=True)
    T_true = T_cg if eih else W
    tracks, vis = [], []
    for f, q in enumerate(qs):
        L, Tc, p, uv, z = proj(q)
        vis.append(unoccluded(q))
        if eih:
            r = post("/render_wrist", dict(scene=a.scene, q=[float(v) for v in q], side=a.cam, offsets=False))
            loc = (np.linalg.inv(L[grip]) @ np.append(p, 1))[:3]   # 그리퍼 좌표의 기준점 (방법의 FK)
        else:
            r = post("/render", dict(scene=a.scene, q=[float(v) for v in q], offsets=False))
            loc = p
        Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB").save(out / "frames" / f"{f:06d}.png")
        kp = dict(location=loc.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist())
        kps = [dict(name=f"dummy{i}", **kp) for i in range(8)] + [dict(name="tracked_point", **kp)]
        tracks.append(uv.tolist())
        obj = {"class": "r1pro", "visibility": int(vis[-1]), "location": uv.tolist(), "camera_intrinsics": K.tolist(),
               "local_to_world_matrix": T_true.tolist(), "keypoints": kps, "eef_pos": [loc.tolist()],
               "joint_positions": [float(v) for v in q], "cartesian_position": [loc.tolist()]}
        (out / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
    tr = np.asarray(tracks)
    meta = dict(robot="r1pro", mode="eye_in_hand" if eih else "eye_to_hand", scene=a.scene, cam=a.cam, frames=a.frames, seed=a.seed,
                point=(f"{a.ref} (torso_link4 {np.round(P_ref, 4).tolist()})" if eih else f"{grip} origin"),
                reference_frame=grip if eih else "torso_link4", w2c=T_true.tolist(), K=K.tolist(), width=N, height=N,
                waypoints=[w.tolist() for w in wps], visible_frac=float(np.mean(vis)), search_seconds=t1 - t0,
                render_seconds=time.time() - t1, track_px_extent=(tr.max(0) - tr.min(0)).tolist())
    (out / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: FK + true camera, frame 0"}))
    print(f"{a.cam}: {a.frames} frames, point {meta['point']}, click {np.round(tracks[0], 1).tolist()}, visible {np.mean(vis):.2f}, "
          f"extent px {np.round(meta['track_px_extent']).tolist()}, search {t1 - t0:.0f} s, render {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
