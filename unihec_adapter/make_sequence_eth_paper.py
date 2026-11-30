"""Kalib EtH 시퀀스, 논문 Sec. IV-A1 동작 (무작위 방향 1 s, 전환, 10 회, 30 Hz -> 301 프레임) + 그리퍼 몸체 표면 추적점.

벤치 장면 s 의 외부 카메라 k (서버 장면 3s+k) 마다 따로: 홈 자세에서 시작, 손(panda_link8) 방향 고정, 위치만 이동.
속도 --speeds 중 가능한 가장 빠른 것 (구간마다; 논문 미기재), 시작 위치 주변 ±--box m.
거부: IK 실패·관절 한계·자기/테이블 충돌(SAPIEN 접촉)·추적점이 화면 밖(여유 --margin)·렌더 깊이로 가려짐(구간 중간·끝 검사).
추적점: surface_point.pick (손 축 z 0.01 m 의 투영 화소에서 깊이 되투영한 검은 커플링 앞면, 흰 플랜지 경계) — 카메라별.
oracle click = 첫 프레임 참 투영. 엔코더 오프셋 없음. 출력 OUT/cam{k}/(frames, click.json, sequence_meta.json).
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import base64
import io

import make_sequence
import surface_point as sp
from make_sequence import HOME, links, project
from make_sequence_eih import HIGH, LOW, URDF
from make_sequence_eih_paper import Collision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--cams", default="0,1,2")
    ap.add_argument("--segments", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speeds", default="0.3,0.2,0.12")
    ap.add_argument("--box", type=float, default=0.4)
    ap.add_argument("--margin", type=float, default=40)
    ap.add_argument("--axis-z", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    col = Collision(URDF)
    make_sequence.LOCAL_FK = col.links_of
    speeds = [float(v) for v in a.speeds.split(",")]
    for k in [int(c) for c in a.cams.split(",")]:
        sid = 3 * a.scene + k
        sc = json.loads(urllib.request.urlopen(f"{make_sequence.URL}/scene?id={sid}", timeout=60).read())
        K, W, Wd, Hd = np.asarray(sc["K"]), np.asarray(sc["w2c"]), sc["width"], sc["height"]
        out = a.out / f"cam{k}"
        (out / "frames").mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ph, uv0, _ = sp.pick(sid, HOME, K, W, a.axis_z)

        def fk_ok(q):
            if np.any(q < LOW + 0.02) or np.any(q > HIGH - 0.02):
                return False
            uv, z = project(K, W, sp.point_base(links(q), ph))
            return z > 0.1 and a.margin <= uv[0] <= Wd - a.margin and a.margin <= uv[1] <= Hd - a.margin and not col.collides(q)

        def vis(q):
            _, d, _ = sp.render_depth(sid, q)
            return sp.visible(d, K, W, sp.point_base(links(q), ph))[0]

        rng = np.random.default_rng([a.seed, a.scene, 41, k])
        T0 = links(HOME)["panda_link8"]
        R0, p0 = T0[:3, :3], T0[:3, 3]
        n = a.fps
        qs, q, p, seg_log = [HOME.copy()], HOME.copy(), p0.copy(), []
        for sgi in range(a.segments):
            done = False
            for v in speeds:
                step = v / a.fps
                for tries in range(60):
                    d = rng.normal(size=3); d /= np.linalg.norm(d)
                    pe = p + d * step * n
                    if np.any(np.abs(pe - p0) > a.box):
                        continue
                    seg, qq, good = [], q, True
                    for f in range(1, n + 1):
                        T = np.eye(4); T[:3, :3] = R0; T[:3, 3] = p + d * step * f
                        qn, okk = col.ik(T, qq)
                        if not okk or np.linalg.norm(links(qn)["panda_link8"][:3, 3] - T[:3, 3]) > 1e-3 \
                                or np.abs(qn - qq).max() > 0.1 or not fk_ok(qn):
                            good = False
                            break
                        seg.append(qn); qq = qn
                    if good and vis(seg[n // 2 - 1]) and vis(seg[-1]):
                        qs += seg; q = seg[-1]; p = pe; done = True
                        seg_log.append(dict(direction=d.tolist(), speed=v, tries=tries + 1))
                        break
                if done:
                    break
            if not done:
                raise SystemExit(f"cam{k} 구간 {sgi}: 가능한 방향 없음")
            print(f"cam{k} segment {sgi}: v {seg_log[-1]['speed']} dir {np.round(d, 2).tolist()} ({seg_log[-1]['tries']} tries)", flush=True)
        t1 = time.time()
        tracks, visf = [], []
        for f, q in enumerate(qs):
            L = links(q)
            pb = sp.point_base(L, ph)
            r, d, _ = sp.render_depth(sid, q)
            v, uv, _ = sp.visible(d, K, W, pb)
            visf.append(v)
            Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB").save(out / "frames" / f"{f:06d}.png")
            names = [f"panda_link{i}" for i in range(8)]
            kps = [dict(name=nm, location=L[nm][:3, 3].tolist(), projected_location=project(K, W, L[nm][:3, 3])[0].tolist(),
                        predicted_location=project(K, W, L[nm][:3, 3])[0].tolist()) for nm in names]
            kps.append(dict(name="surface_point", location=pb.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist()))
            tracks.append(uv.tolist())
            obj = {"class": "panda", "visibility": int(v), "location": uv.tolist(), "camera_intrinsics": K.tolist(),
                   "local_to_world_matrix": W.tolist(), "keypoints": kps, "eef_pos": [pb.tolist()],
                   "joint_positions": [float(x) for x in q] + [0.0], "cartesian_position": [pb.tolist()]}
            (out / "frames" / f"{f:06d}.json").write_text(json.dumps({"objects": [obj]}, indent=1))
        tr = np.asarray(tracks)
        meta = dict(mode="eye_to_hand_paper_motion", bench_scene=a.scene, cam=k, server_scene=sid, frames=len(qs), seed=a.seed,
                    point=f"surface point (hand frame {np.round(ph, 4).tolist()}, from axis z {a.axis_z})", point_hand=ph.tolist(),
                    w2c=W.tolist(), K=K.tolist(), width=Wd, height=Hd, segments=seg_log, visible_frac=float(np.mean(visf)),
                    search_seconds=t1 - t0, render_seconds=time.time() - t1, track_px_extent=(tr.max(0) - tr.min(0)).tolist())
        (out / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
        (out / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: surface point by FK + true camera, frame 0"}))
        print(f"cam{k}: {len(qs)} frames, point {meta['point']}, visible {np.mean(visf):.2f}, extent px "
              f"{np.round(meta['track_px_extent']).tolist()}, search {t1 - t0:.0f} s, render {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
