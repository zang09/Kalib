"""Kalib 입력 시퀀스 생성: UniHeC Panda 벤치 장면 서버(SAPIEN, :8774)에서 외부 카메라 하나의 연속 궤적을 렌더해
Kalib 형식(000000.png + 000000.json, 프레임별 관절·FK 키포인트·참값 w2c)으로 저장.

- 궤적: 홈 자세 주변의 무작위 관절 waypoint 몇 개를 코사인 보간 (TCP 가 매 프레임 화면 안·카메라 앞에 있는 것만).
- 추적점(keypoint 8): --point tcp(서버 URDF 의 'tcp' 링크 원점) 또는 body(robotiq_2f_85_base 원점 + z 6 cm, Kalib 의 panda_ball 과 같은 손 몸체 위 점).
- 사람 클릭 대신 첫 프레임의 참 카메라·FK 투영("oracle click")을 click.json 에 저장 (run_kalib.py 가 사용).
- 벤치와 같은 조건 (tools/research/bench_franka_joint.py): 벤치 장면 s 의 외부 카메라 k = 서버 장면 3s+k, 참 K.
  엔코더 오프셋은 기본 끔 (--q-offset-deg 0, dq = 0). 켜면 장면의 로봇은 q + dq (dq = deg2rad(rng([seed, s, 13]).uniform(-1, 1, 5)), 관절 1..5), Kalib 은 q 만 받음
  (json 의 joint_positions·keypoint location = FK(q)); 클릭·참 투영(projected_location)은 참 카메라·q + dq.
- 한 장면의 세 카메라는 같은 궤적(로봇 동작 하나를 세 카메라가 봄). 출력: OUT/cam{k}/frames, click.json, sequence_meta.json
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

URL = __import__("os").environ.get("KALIB_SIM_URL", "http://127.0.0.1:8774")   # 장면 서버 (같은 설정의 복제 서버 가능)
HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


def post(path, req):
    r = urllib.request.Request(f"{URL}/{path}", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


LOCAL_FK = None   # 설정되면 (q -> {링크: 4x4}) 서버 대신 이것으로 FK (서버 /links 와 같은 URDF·같은 결과; 서버가 붐빌 때)


def links(q):
    if LOCAL_FK is not None:
        return LOCAL_FK(q)
    r = post("links", {"q": [float(v) for v in q]})
    return dict(zip(r["names"], [np.asarray(P) for P in r["poses"]]))


def point_of(L, which):
    if which == "tcp":
        return L["tcp"][:3, 3]
    T = L["robotiq_2f_85_base"]
    return (T @ np.array([0, 0, 0.06, 1.0]))[:3]


def project(K, w2c, p):
    c = w2c[:3, :3] @ p + w2c[:3, 3]
    return (K @ c)[:2] / c[2], c[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=0, help="벤치 장면 s (외부 카메라 k 는 서버 장면 3s+k)")
    ap.add_argument("--cams", default="0,1,2", help="외부 카메라 k 목록")
    ap.add_argument("--q-offset-deg", type=float, default=0.0, help="엔코더 오프셋 크기 (기본 0: q 그대로 렌더; 벤치의 1.0 으로 켤 수 있음)")
    ap.add_argument("--q-offset-joints", default="1,2,3,4,5")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--waypoints", type=int, default=5)
    ap.add_argument("--amp", type=float, default=0.5, help="waypoint 관절 범위 (rad, 홈 기준 ±)")
    ap.add_argument("--point", default="body", choices=["tcp", "body"])
    ap.add_argument("--margin", type=float, default=60, help="추적점이 화면 가장자리에서 떨어질 최소 px")
    ap.add_argument("--seed", type=int, default=0, help="벤치 seed (dq) 와 궤적 seed")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cams = [int(c) for c in a.cams.split(",")]
    sids = {k: 3 * a.scene + k for k in cams}
    sc = {k: json.loads(urllib.request.urlopen(f"{URL}/scene?id={i}", timeout=60).read()) for k, i in sids.items()}
    w2c = {k: np.asarray(v["w2c"]) for k, v in sc.items()}
    K = {k: np.asarray(v["K"]) for k, v in sc.items()}
    W, H = sc[cams[0]]["width"], sc[cams[0]]["height"]
    J = [int(x) for x in a.q_offset_joints.split(",")]
    dq_true = np.deg2rad(np.random.default_rng([a.seed, a.scene, 13]).uniform(-a.q_offset_deg, a.q_offset_deg, len(J)))

    def shown(q):                                    # 장면의 로봇: q + dq (방법은 q 만 받음)
        q = np.array(q, np.float64)
        q[J] += dq_true
        return q

    rng = np.random.default_rng([a.seed, a.scene])

    def ok(q):                                       # 추적점이 모든 카메라 화면 안·앞 (참 자세 q + dq)
        p = point_of(links(shown(q)), a.point)
        for k in cams:
            uv, z = project(K[k], w2c[k], p)
            if not (z > 0.1 and a.margin <= uv[0] <= W - a.margin and a.margin <= uv[1] <= H - a.margin):
                return False
        return True

    # waypoint: 홈에서 시작, 구간 중간점까지 화면 안인 것만
    assert ok(HOME), "홈 자세의 추적점이 어떤 카메라 화면 밖"
    wps, tries = [HOME], 0
    while len(wps) < a.waypoints:
        tries += 1
        assert tries < 5000, "waypoint 를 못 찾음 (--amp/--margin 조정)"
        q = HOME + rng.uniform(-a.amp, a.amp, 7)
        q[3] = np.clip(q[3], -3.0, -0.2)
        if all(ok(wps[-1] + s * (q - wps[-1])) for s in (0.25, 0.5, 0.75, 1.0)):
            wps.append(q)
    seg = len(wps) - 1
    qs = []
    for f in range(a.frames):
        s = f / (a.frames - 1) * seg
        k = min(int(s), seg - 1)
        t = 0.5 - 0.5 * np.cos(np.pi * (s - k))
        qs.append(wps[k] + t * (wps[k + 1] - wps[k]))

    t0 = time.time()
    names = [f"panda_link{i}" for i in range(8)]
    tracks = {k: [] for k in cams}
    outs = {k: a.out / f"cam{k}" for k in cams}
    for d in outs.values():
        (d / "frames").mkdir(parents=True, exist_ok=True)
    LQ = [(links(q), links(shown(q))) for q in qs]  # 방법의 FK(q), 참 자세(q + dq)
    for k in cams:                                   # 카메라(서버 장면)별로 모든 프레임 (장면 전환은 서버가 다시 지어 느림)
        for f, q in enumerate(qs):
            Lq, Lt = LQ[f]
            pts = [Lq[n][:3, 3] for n in names] + [point_of(Lq, a.point)]
            pts_t = [Lt[n][:3, 3] for n in names] + [point_of(Lt, a.point)]
            r = post("render", {"scene": sids[k], "q": [float(v) for v in shown(q)]})
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB"))
            Image.fromarray(img).save(outs[k] / "frames" / f"{f:06d}.png")
            kps = []
            for n, p, pt in zip(names + [f"{a.point}_point"], pts, pts_t):
                uv, _ = project(K[k], w2c[k], pt)       # 참 투영 (평가·oracle click 용)
                kps.append(dict(name=n, location=p.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist()))
            tracks[k].append(kps[-1]["projected_location"])
            obj = {"class": "panda", "visibility": 1, "location": kps[-1]["projected_location"], "camera_intrinsics": K[k].tolist(),
                   "local_to_world_matrix": w2c[k].tolist(), "keypoints": kps, "eef_pos": [pts[-1].tolist()],
                   "joint_positions": [float(v) for v in q] + [0.0], "cartesian_position": [pts[-1].tolist()]}
            (outs[k] / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
    sec = time.time() - t0
    for k in cams:
        tr = np.asarray(tracks[k])
        meta = dict(bench_scene=a.scene, cam=k, server_scene=sids[k], frames=a.frames, point=a.point, seed=a.seed,
                    dq_deg=np.degrees(dq_true).tolist(), dq_joints=J, waypoints=[w.tolist() for w in wps],
                    w2c=w2c[k].tolist(), K=K[k].tolist(), width=W, height=H, render_seconds_all_cams=sec,
                    track_px_extent=(tr.max(0) - tr.min(0)).tolist())
        (outs[k] / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
        # oracle click: 첫 프레임에서 참 카메라·참 자세(q + dq)로 투영한 점 (사람이 이미지에 찍을 위치)
        (outs[k] / "click.json").write_text(json.dumps({"click": [tracks[k][0]], "how": "oracle: FK(q+dq) + true camera, frame 0"}))
        print(f"cam{k} (server scene {sids[k]}): {a.frames} frames, click {np.round(tracks[k][0], 1).tolist()}, "
              f"track extent px {np.round(meta['track_px_extent']).tolist()}")
    print(f"rendered {len(cams)} cams x {a.frames} frames in {sec:.0f} s; dq deg {np.round(np.degrees(dq_true), 3).tolist()}")

if __name__ == "__main__":
    main()
