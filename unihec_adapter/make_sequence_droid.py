"""Kalib 입력 시퀀스: UniHeC DROID 벤치의 한 쌍(에피소드·외부 카메라)을 Kalib 형식으로.

입력은 UniHeC tools/research/droid_baseline_export.py 의 <pair>/ (frames/*.png 640x360 연속 클립, meta.json) 와
사람 클릭 tools/annotate/kalib_click.py 의 clicks.json (click.png = 클립 첫 프레임 1280x720 에서 두 손가락 끝 패드).
- 추적점(keypoint 8): 두 손가락 끝 실리콘 패드의 중점, 기록된 관절(엔코더 그대로)의 FK (meta.finger_mid_base, 베이스 좌표).
- 클릭: 두 클릭의 중점 x meta.scale (640x360 화소). 사람 클릭 (Kalib 데모와 같음, oracle 아님).
- 참 w2c(meta.T_gt, DROID-3D 를 엔코더 좌표로)는 평가·추적 오차 진단(projected_location)에만.
출력: OUT/frames/{000000.png, 000000.json}, click.json, sequence_meta.json (run_kalib.py 의 입력)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=Path, required=True, help="droid_baseline_export.py 의 <dir>/<k>")
    ap.add_argument("--clicks", type=Path, required=True, help="kalib_click.py 의 clicks.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--point", choices=["mid", "pad"], default="mid",
                    help="mid: 두 패드 끝의 중점 / pad: 패드 끝 하나 (표면 위의 점; 클릭 중 left 패드에 해당하는 것, 이름 붙이기에만 시작 프레임의 참조 투영 사용)")
    a = ap.parse_args()
    meta = json.loads((a.pair / "meta.json").read_text())
    c = json.loads(a.clicks.read_text()).get(a.pair.name)
    if not c or len(c) != 2:
        raise SystemExit(f"{a.pair.name}: 클릭 없음 또는 미완성 ({c})")
    track = meta["finger_mid_base"]
    if a.point == "mid":
        click = (np.mean(np.asarray(c, float), 0) * meta["scale"]).tolist()
    else:                                            # left 패드: 두 클릭 중 참조 투영의 left 패드에 가까운 쪽
        cs = np.asarray(c, float) * meta["scale"]
        refl = np.asarray(meta["finger_left_ref_px0"])
        click = cs[int(np.argmin(np.linalg.norm(cs - refl, axis=1)))].tolist()
        track = meta["finger_left_base"]
    K, T = np.asarray(meta["K"]), np.asarray(meta["T_gt"])
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    for j, (P, q, g) in enumerate(zip(track, meta["joints"], meta["gripper_position"])):
        shutil.copy(a.pair / "frames" / f"{j:06d}.png", a.out / "frames" / f"{j:06d}.png")
        P = np.asarray(P)
        x = T[:3, :3] @ P + T[:3, 3]
        uv = ((K @ x)[:2] / x[2]).tolist()           # 참 투영: 추적 오차 진단용 (방법은 쓰지 않음)
        kps = [dict(name=f"unused{i}", location=P.tolist(), projected_location=uv, predicted_location=uv) for i in range(8)]
        kps.append(dict(name="fingertip_mid", location=P.tolist(), projected_location=uv, predicted_location=uv))
        obj = {"class": "panda", "visibility": 1, "location": uv, "camera_intrinsics": K.tolist(), "local_to_world_matrix": T.tolist(),
               "keypoints": kps, "eef_pos": [P.tolist()], "joint_positions": [float(v) for v in q] + [float(g)],
               "cartesian_position": [P.tolist()]}
        (a.out / "frames" / f"{j:06d}.json").write_text(json.dumps({"objects": [obj]}))
    (a.out / "click.json").write_text(json.dumps({"click": [click], "how": f"person: {'midpoint of the two fingertip pads' if a.point == 'mid' else 'one fingertip pad (left)'}, frame 0"}))
    (a.out / "sequence_meta.json").write_text(json.dumps(dict(name=meta["name"], index=meta["index"], frames=meta["frames"],
                                                              w2c=meta["T_gt"], K=meta["K"], width=meta["width"], height=meta["height"])))
    print(f"{a.pair.name} {meta['name']}: {len(meta['frames'])} frames, click {np.round(click, 1).tolist()}")


if __name__ == "__main__":
    main()
