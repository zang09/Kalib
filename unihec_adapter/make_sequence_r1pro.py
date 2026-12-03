"""Kalib 입력 시퀀스: Galaxea R1 Pro 장면 서버(tools/research/r1pro_sim.py, :8775) 의 카메라 하나.

- head (EtH, 기준 좌표 torso_link4): 추적점 = 한 그리퍼 몸체의 표면 점 (기본 --head-point surface: 시작 자세에서 카메라 ->
  {side}_gripper_link 원점 광선이 그리퍼(몸체·D405·손가락, 서로 고정)에 처음 닿는 점을 그리퍼 좌표에 고정; Panda 프로토콜의
  surface_point.pick 과 같은 역할. --head-point origin: 예전의 링크 원점 = 몸체 안쪽 점, 보는 방향에 따라 표면과 최대 8 cm 어긋남).
  keypoint location = torso_link4 좌표의 그 점 (FK(q)), 참 w2c = 장면의 w2c (torso_link4 -> 카메라), K 720x720.
- left / right (EiH, Kalib 논문 Sec. III-D): 몸통에 고정된 기준점 P_ref (torso_link4 좌표; --ref 의 이름 붙은 점으로 가는 광선이
  시작 자세에서 고정 몸체에 처음 닿는 표면 점 — 이름 붙은 base_x_h0.20 자체는 손목에서 늘 베이스 윗판에 가려짐) 를 손목 카메라로 추적,
  keypoint location = 그리퍼 좌표의 P_ref (inv(T_torso_gripper(q)) P_ref), 참 = 장면의 wrist_true (카메라 <- 그리퍼), KW wrist_width x wrist_height (D405: 640x360).
  손목 카메라 자신의 하우징({side}_d405_link)은 서버가 그 렌더에서 숨기므로 가림 검사에서도 뺀다.
- 엔코더 오프셋 없음: 서버 렌더는 offsets=False (q 그대로). 몸통은 서버와 같은 리셋 자세, 베이스 고정.
- 궤적: 무작위 팔 관절 표본 중 추적점이 화면 안(여유 --margin)·깊이 범위·메쉬 광선으로 안 가려진 자세에서 시작, 근처 waypoint 를
  코사인 보간 (waypoint·구간 중간 검사). 매 프레임 가림 여부 기록. 자기 충돌 검사 없음.
- oracle click: 첫 프레임에서 참 카메라·참 자세로 추적점 투영.
- 검증용 기록: 프레임마다 추적점 화소가 서버의 로봇 마스크 안인지 (sequence_meta.json point_on_robot_mask_frac).
- 서버 주소: --url 또는 환경변수 KALIB_SIM_URL (기본 :8775).
"""
import argparse
import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from r1pro_fk import URDF, R1ProFK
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
    ap.add_argument("--url", default=os.environ.get("KALIB_SIM_URL", "http://127.0.0.1:8775"))
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--cam", required=True, choices=["head", "left", "right"])
    ap.add_argument("--point-side", default="left", help="head: 추적할 그리퍼 (left|right)")
    ap.add_argument("--head-point", default="surface", choices=["surface", "origin"])
    ap.add_argument("--ref", default="base_x_h0.20", help="EiH 기준점 (ref_point)")
    ap.add_argument("--no-ref-surface", action="store_true", help="EiH: 이름 붙은 기준점 그대로 (기본: 시작 자세에서 카메라 -> 그 점 "
                    "광선이 고정 몸체(베이스·몸통·머리)에 처음 닿는 표면 점; Panda 프로토콜의 --ref-surface 와 같은 역할)")
    ap.add_argument("--tries", type=int, default=600, help="시작 후보 하나에서 waypoint 무작위 시도 횟수 (넘으면 다음 후보)")
    ap.add_argument("--motion", default="joint", choices=["joint", "paper"],
                    help="joint: 관절 공간 무작위 waypoint (코사인 보간, 그리퍼 방향도 바뀜). paper: Kalib 논문 Sec. IV-A1 / Panda 프로토콜 "
                         "(make_sequence_eth_paper.py, make_sequence_eih_paper.py) 의 동작 = 그리퍼 방향 고정, 무작위 방향으로 1 s 직선 x "
                         "--segments, --fps (프레임 = segments x fps + 1; --frames 무시), 속도 --speeds 중 가능한 가장 빠른 것, 시작점 ±--box m; "
                         "한 팔만 움직임 (head: --point-side 팔, 손목: 그 카메라의 팔), 수치 IK (감쇠 최소제곱)")
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speeds", default="0.45,0.3,0.2")
    ap.add_argument("--box", type=float, default=0.6)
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
        K, NW, NH = np.asarray(sc["KW"]), sc.get("wrist_width", sc["wrist_size"]), sc.get("wrist_height", sc["wrist_size"])
        T_cg = np.asarray(sc["wrist_true"][a.cam])            # 카메라 <- 그리퍼 (참)
        grip = f"{a.cam}_gripper_link"
        P_nom = ref_point(S, a.ref)
        Pref = [P_nom]
        _a, _b = fk.links(fk.low * 0.5), fk.links(fk.high * 0.5)
        allowed = [l for l in _a if np.allclose(_a[l], _b[l])]      # links fixed to torso_link4 (base, torso, head)
        cam_pose = lambda L: L[grip] @ np.linalg.inv(T_cg)    # noqa: E731  torso_link4 <- 카메라
        point = lambda L: Pref[0]                             # noqa: E731
        tol = 0.01
        skip = tuple(l for l in (f"{a.cam}_d405_link", f"{a.cam}_realsense_link") if l in fk.u.link_map)   # hidden in its own render
    else:
        K, NW, NH = np.asarray(sc["K"]), sc["width"], sc["height"]
        W = np.asarray(sc["w2c"])                             # torso_link4 -> 카메라 (참)
        grip = f"{a.point_side}_gripper_link"
        cam_pose = lambda L: np.linalg.inv(W)                 # noqa: E731
        ph = [np.zeros(3)]                                    # 추적점 (그리퍼 좌표); surface: 시작 자세에서 정함
        point = lambda L: (L[grip] @ np.append(ph[0], 1))[:3]  # noqa: E731
        tol = 0.08                                            # 그리퍼 몸통 안의 점(origin): 자기 껍데기까지는 허용
        skip = ()
        allowed = [l for l in fk.u.link_map if l.startswith(f"{a.point_side}_gripper") or l in (f"{a.point_side}_d405_link", f"{a.point_side}_realsense_link")]

    def proj(q):
        L = fk.links(q)
        Tc = cam_pose(L)
        p = point(L)
        w = np.linalg.inv(Tc)
        c = w[:3, :3] @ p + w[:3, 3]
        return L, Tc, p, (K @ c)[:2] / c[2], c[2]

    def ok_fk(q):
        _, _, _, uv, z = proj(q)
        return zmin <= z <= zmax and a.margin <= uv[0] <= NW - a.margin and a.margin <= uv[1] <= NH - a.margin

    def unoccluded(q):
        L, Tc, p, _, _ = proj(q)
        h, d = S.first_hit(L, Tc[:3, 3], p, skip)
        return h >= d - tol

    arm_side = a.cam if eih else a.point_side
    arm_idx = list(range(7)) if arm_side == "left" else list(range(7, 14))
    speeds = [float(v) for v in a.speeds.split(",")]

    def paper_motion(q0):
        """(frames' q, segment log) or (None, log so far): fixed gripper orientation, straight 1 s segments in random directions"""
        T0 = fk.link_pose(q0, grip)
        R0, p0 = T0[:3, :3], T0[:3, 3].copy()
        n = a.fps
        qs_, q, p, log = [np.array(q0)], np.array(q0), p0.copy(), []
        for _ in range(a.segments):
            done = False
            for v in speeds:
                for tries in range(60):
                    d = rng.normal(size=3); d /= np.linalg.norm(d)
                    pe = p + d * v
                    if np.any(np.abs(pe - p0) > a.box):
                        continue
                    seg_, qq, good = [], q, True
                    for f in range(1, n + 1):
                        T = np.eye(4); T[:3, :3] = R0; T[:3, 3] = p + d * v / a.fps * f
                        qn, okk = fk.ik(T, qq, arm_idx, grip)
                        if not okk or np.any(qn < fk.low + 0.02) or np.any(qn > fk.high - 0.02) or np.abs(qn - qq).max() > 0.1 \
                                or not ok_fk(qn) or (f % 5 == 0 and not unoccluded(qn)):
                            good = False
                            break
                        seg_.append(qn); qq = qn
                    if good:
                        qs_ += seg_; q = seg_[-1]; p = pe; done = True
                        log.append(dict(direction=d.tolist(), speed=v, tries=tries + 1))
                        break
                if done:
                    break
            if not done:
                return None, log
        return qs_, log

    qs_p, seg_log = None, []
    t0 = time.time()
    rng = np.random.default_rng([a.seed, a.scene, {"head": 1, "left": 2, "right": 3}[a.cam]])
    cands = [q for q in rng.uniform(fk.low, fk.high, (a.samples, 14)) if ok_fk(q)]
    print(f"{len(cands)} / {a.samples} random poses see the point (FK)", flush=True)
    surface = (not a.no_ref_surface) if eih else a.head_point == "surface"
    tol0 = tol
    wps = None
    for ci, q0 in enumerate(cands):       # the first candidate start from which the whole waypoint chain is found
        if eih:
            Pref[0] = P_nom
        else:
            ph[0] = np.zeros(3)
        tol = tol0
        note = ""
        if surface:                       # the nominal point's ray: the surface it first meets (the gripper itself / a static body link)
            L, Tc, p, _, _ = proj(q0)
            h, d, who = S.hit(L, Tc[:3, 3], p, skip)
            if who not in allowed or h > d + 0.02:
                continue
            ps = Tc[:3, 3] + (p - Tc[:3, 3]) / d * h
            if eih:
                Pref[0] = ps      # static link: torso_link4 coordinates
                note = f"surface reference point on {who}: torso_link4 {np.round(ps, 4).tolist()} ({(d - h) * 1000:.0f} mm in front of {a.ref})"
            else:
                ph[0] = (np.linalg.inv(L[grip]) @ np.append(ps, 1))[:3]
                tol = 0.005
                note = f"surface point on {who}: gripper frame {np.round(ph[0], 4).tolist()} ({(d - h) * 1000:.0f} mm in front of the link origin)"
        if not (ok_fk(q0) and unoccluded(q0)):
            continue
        if a.motion == "paper":
            qs_p, seg_log = paper_motion(q0)
            if qs_p is not None:
                wps = [q0, qs_p[-1]]
                print(f"start = candidate {ci}. {note}", flush=True)
                break
            print(f"candidate {ci}: paper motion stuck after {len(seg_log)} / {a.segments} segments, next start", flush=True)
            continue
        chain, tries = [q0], 0
        while len(chain) < a.waypoints and tries < a.tries:
            tries += 1
            q = np.clip(chain[-1] + rng.uniform(-a.amp, a.amp, 14), fk.low, fk.high)
            if all(ok_fk(chain[-1] + s * (q - chain[-1])) for s in (0.2, 0.4, 0.6, 0.8, 1.0)) and \
                    all(unoccluded(chain[-1] + s * (q - chain[-1])) for s in (0.5, 1.0)):
                chain.append(q)
        if len(chain) == a.waypoints:
            wps = chain
            print(f"start = candidate {ci} ({tries} waypoint draws). {note}", flush=True)
            break
        print(f"candidate {ci}: only {len(chain)} / {a.waypoints} waypoints in {tries} draws, next start", flush=True)
    assert wps is not None, "no start pose with a full waypoint chain (point in view and unoccluded)"
    seg = len(wps) - 1
    qs = []
    if a.motion == "paper":
        a.frames = len(qs_p)
    for f in range(a.frames):
        s = f / (a.frames - 1) * seg
        k = min(int(s), seg - 1)
        t = 0.5 - 0.5 * np.cos(np.pi * (s - k))
        qs.append(wps[k] + t * (wps[k + 1] - wps[k]))
    if a.motion == "paper":
        qs = qs_p
    t1 = time.time()

    out = a.out / a.cam
    (out / "frames").mkdir(parents=True, exist_ok=True)
    T_true = T_cg if eih else W
    tracks, vis, onmask = [], [], []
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
        mk = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127
        ui, vi = int(round(uv[0])), int(round(uv[1]))
        onmask.append(bool(mk[max(vi - 1, 0):vi + 2, max(ui - 1, 0):ui + 2].any()) if 0 <= ui < NW and 0 <= vi < NH else False)
        kp = dict(location=loc.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist())
        kps = [dict(name=f"dummy{i}", **kp) for i in range(8)] + [dict(name="tracked_point", **kp)]
        tracks.append(uv.tolist())
        obj = {"class": "r1pro", "visibility": int(vis[-1]), "location": uv.tolist(), "camera_intrinsics": K.tolist(),
               "local_to_world_matrix": T_true.tolist(), "keypoints": kps, "eef_pos": [loc.tolist()],
               "joint_positions": [float(v) for v in q], "cartesian_position": [loc.tolist()]}
        (out / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
    tr = np.asarray(tracks)
    meta = dict(robot="r1pro", mode="eye_in_hand" if eih else "eye_to_hand", scene=a.scene, cam=a.cam, frames=a.frames, seed=a.seed,
                point=(f"{a.ref}{' surface' if surface else ''} (torso_link4 {np.round(Pref[0], 4).tolist()})" if eih else
                       f"{grip} {a.head_point} point (gripper frame {np.round(ph[0], 4).tolist()})"),
                url=a.url, urdf=URDF, motion=a.motion, segments=seg_log, waypoints_n=a.waypoints, amp=a.amp,
                point_on_robot_mask_frac=float(np.mean(onmask)),
                point_on_robot_mask_frac_visible=float(np.mean([m for m, v in zip(onmask, vis) if v])) if any(vis) else None,
                reference_frame=grip if eih else "torso_link4", w2c=T_true.tolist(), K=K.tolist(), width=NW, height=NH,
                waypoints=[w.tolist() for w in wps], visible_frac=float(np.mean(vis)), search_seconds=t1 - t0,
                render_seconds=time.time() - t1, track_px_extent=(tr.max(0) - tr.min(0)).tolist())
    (out / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
    (out / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: FK + true camera, frame 0"}))
    print(f"{a.cam}: {a.frames} frames, point {meta['point']}, click {np.round(tracks[0], 1).tolist()}, visible {np.mean(vis):.2f}, on robot mask {np.mean(onmask):.2f}, "
          f"extent px {np.round(meta['track_px_extent']).tolist()}, search {t1 - t0:.0f} s, render {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
