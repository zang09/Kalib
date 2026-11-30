"""기존 EtH 시퀀스(make_sequence.py 출력)의 추적점만 그리퍼 몸체 표면 점(surface_point.pick)으로 바꾼 사본을 만든다 (재렌더 없음;
가림 확인용 깊이 렌더만). 사용: python retarget_point.py --src RUN/cam0 --dst NEW/cam0 --server-scene 0"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

import surface_point as sp
from make_sequence import links, project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--server-scene", type=int, required=True)
    ap.add_argument("--axis-z", type=float, default=0.01)
    a = ap.parse_args()
    meta = json.loads((a.src / "sequence_meta.json").read_text())
    K, W = np.asarray(meta["K"]), np.asarray(meta["w2c"])
    if a.dst.exists():
        shutil.rmtree(a.dst)
    (a.dst / "frames").mkdir(parents=True)
    js = sorted((a.src / "frames").glob("*.json"))
    q0 = np.asarray(json.loads(js[0].read_text())["objects"][0]["joint_positions"][:7])
    ph, uv0, z0 = sp.pick(a.server_scene, q0, K, W, a.axis_z)
    tracks, vis = [], []
    for jp in js:
        o = json.loads(jp.read_text())
        q = np.asarray(o["objects"][0]["joint_positions"][:7])
        p = sp.point_base(links(q), ph)
        _, d, _ = sp.render_depth(a.server_scene, q)
        v, uv, _ = sp.visible(d, K, W, p)
        vis.append(v)
        kp = o["objects"][0]["keypoints"][8]
        kp.update(name="surface_point", location=p.tolist(), projected_location=uv.tolist(), predicted_location=uv.tolist())
        o["objects"][0]["location"] = uv.tolist(); o["objects"][0]["eef_pos"] = [p.tolist()]; o["objects"][0]["cartesian_position"] = [p.tolist()]
        (a.dst / "frames" / jp.name).write_text(json.dumps(o, indent=1))
        os.link(a.src / "frames" / jp.name.replace(".json", ".png"), a.dst / "frames" / jp.name.replace(".json", ".png"))
        tracks.append(uv.tolist())
    tr = np.asarray(tracks)
    meta.update(point=f"surface point (hand frame {np.round(ph, 4).tolist()}, from axis z {a.axis_z})", point_hand=ph.tolist(),
                visible_frac=float(np.mean(vis)), track_px_extent=(tr.max(0) - tr.min(0)).tolist(), retargeted_from=str(a.src))
    (a.dst / "sequence_meta.json").write_text(json.dumps(meta, indent=1))
    (a.dst / "click.json").write_text(json.dumps({"click": [tracks[0]], "how": "oracle: surface point by FK + true camera, frame 0"}))
    print(f"{a.dst.name}: point {np.round(ph, 4).tolist()}, click {uv0}, visible {np.mean(vis):.2f}, extent px {np.round(meta['track_px_extent']).tolist()}")


if __name__ == "__main__":
    main()
