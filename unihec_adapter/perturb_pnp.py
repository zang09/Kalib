"""섭동 벤치: Kalib 의 추적 결과(이미 돌린 run 의 pred_tracks)는 그대로, PnP 만 초기 자세에서 시작.
초기 자세 W0 = se3_exp(w) @ W_true (왼쪽 섭동, unihec.model.drrobot.se3_exp 와 같은 식), w = rng.standard_normal(6),
w[:3] *= trans_mm/1000/sqrt(3), w[3:] *= deg2rad(rot_deg)/sqrt(3); 수준 LP 2°/20 mm, MP 5°/50 mm, HP 10°/100 mm (rms).
rng: 외부 카메라 k = default_rng([0, s, 29, k]), 손목 = default_rng([0, s, 23]) (카메라마다 새로, 세 수준이 같은 draw).
PnP: cv2.solvePnP(ITERATIVE, useExtrinsicGuess=True, W0 의 rvec/tvec) 한 번 (Kalib 의 무유도 풀이 대신).
프레임: 이전 run 과 같음 (외부: Kalib 의 첫 창 N-1 프레임, 손목 논문 재구현: 전체).

  python perturb_pnp.py --scene 0 --run ext0=DIR/cam0 ext1=DIR/cam1 ext2=DIR/cam2 wrist=DIR/wrist --out result.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

LEVELS = {"LP": (2.0, 20.0), "MP": (5.0, 50.0), "HP": (10.0, 100.0)}


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def se3_exp(xi):
    rho, om = xi[:3], xi[3:]
    th2 = om @ om; th = np.sqrt(th2 + 1e-24)
    Wm = skew(om); W2 = Wm @ Wm
    if th2 < 1e-8:
        A, B, C = 1 - th2 / 6, 0.5 - th2 / 24, 1 / 6 - th2 / 120
    else:
        A, B, C = np.sin(th) / th, (1 - np.cos(th)) / th2, (th - np.sin(th)) / (th2 * th)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + A * Wm + B * W2
    T[:3, 3] = (np.eye(3) + B * Wm + C * W2) @ rho
    return T


def errors(T, T_gt):
    R = T[:3, :3] @ T_gt[:3, :3].T
    rot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    c, c_gt = -T[:3, :3].T @ T[:3, 3], -T_gt[:3, :3].T @ T_gt[:3, 3]
    return float(rot), float(np.linalg.norm(c - c_gt) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", nargs="+", required=True, help="name=dir (name: ext0|ext1|ext2|wrist)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {}
    for spec in a.run:
        name, d = spec.split("="); d = Path(d)
        meta = json.loads((d / "sequence_meta.json").read_text())
        res = json.loads((d / "result.json").read_text())
        W_true = np.asarray(meta["w2c"])
        tr = np.load(d / "frames/Kalib/saved_frames_visibility/tracker_data/pred_tracks.npy")[0, :, 0].astype(np.float64)
        J = [json.loads(p.read_text())["objects"][0] for p in sorted((d / "frames").glob("*.json"))][: len(tr)]
        P3 = np.array([j["keypoints"][8]["location"] for j in J], np.float64)
        K = np.asarray(J[0]["camera_intrinsics"], np.float64)
        n = res["frames_per_pnp_window"]
        key = [a.seed, a.scene, 23] if name == "wrist" else [a.seed, a.scene, 29, int(name[3:])]
        rows[name] = dict(frames_tracked=len(tr), frames_pnp=n, kalib_seconds=res["seconds"]["total"],
                          unguided=res["windows"][0])
        for lv, (deg, mm) in LEVELS.items():
            w = np.random.default_rng(key).standard_normal(6)
            w[:3] *= mm / 1000 / np.sqrt(3); w[3:] *= np.deg2rad(deg) / np.sqrt(3)
            W0 = se3_exp(w) @ W_true
            rv0, _ = cv2.Rodrigues(W0[:3, :3]); tv0 = W0[:3, 3:].copy()
            ok, rv, tv = cv2.solvePnP(P3[:n], tr[:n], K, np.zeros(4), rvec=rv0.copy(), tvec=tv0.copy(),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv[:, 0]
            e0, e = errors(W0, W_true), errors(T, W_true)
            rows[name][lv] = dict(init_rot_deg=e0[0], init_centre_mm=e0[1], rot_deg=e[0], centre_mm=e[1], ok=bool(ok))
            print(f"{name} {lv}: init {e0[0]:.2f} deg / {e0[1]:.1f} mm -> {e[0]:.3f} deg / {e[1]:.1f} mm", flush=True)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
