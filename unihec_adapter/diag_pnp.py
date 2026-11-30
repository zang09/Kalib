"""진단: 같은 프레임·같은 3D 점에서 (1) 참 투영, (2) 참 투영 + 가우시안 잡음 sigma px (draw 여러 번), (3) Kalib 추적 으로
공개 코드 PnP (easycalib solve_pnp: ITERATIVE + 정제, Kalib 첫 창 N-1 프레임). 오차 = 회전 deg / 카메라 중심 mm.
  python diag_pnp.py name=RUN/cam0 ... --sigmas 2,5,10 --draws 20 --out diag.json"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from easycalib.lib.geometric_vision import rtvec_to_matrix, solve_pnp
from perturb_pnp import errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sigmas", default="2,5,10")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = {}
    for spec in a.runs:
        name, d = spec.split("="); d = Path(d)
        meta = json.loads((d / "sequence_meta.json").read_text())
        T_gt = np.asarray(meta["w2c"])
        tr = np.load(d / "frames/Kalib/saved_frames_visibility/tracker_data/pred_tracks.npy")[0, :, 0].astype(np.float64)
        J = [json.loads(p.read_text())["objects"][0] for p in sorted((d / "frames").glob("*.json"))][: len(tr)]
        P = np.array([j["keypoints"][8]["location"] for j in J], np.float64)
        uv = np.array([j["keypoints"][8]["projected_location"] for j in J], np.float64)
        K = np.asarray(J[0]["camera_intrinsics"], np.float64)
        n = len(tr) - 1

        def solve(px):
            ok, t, q, _ = solve_pnp(P[:n], px[:n], K.copy(), refinement=True, method=cv2.SOLVEPNP_ITERATIVE)
            return errors(rtvec_to_matrix(t, q), T_gt) if ok else (np.nan, np.nan)
        r = dict(frames=n, true=solve(uv), tracked=solve(tr), track_err_px=float(np.linalg.norm(tr - uv, axis=1).mean()))
        rng = np.random.default_rng(0)
        for s in (float(v) for v in a.sigmas.split(",")):
            E = np.array([solve(uv + rng.normal(0, s, uv.shape)) for _ in range(a.draws)])
            r[f"sigma{s:g}"] = dict(rot_median=float(np.median(E[:, 0])), rot_p90=float(np.percentile(E[:, 0], 90)),
                                    centre_median=float(np.median(E[:, 1])), centre_p90=float(np.percentile(E[:, 1], 90)))
        # 추적 오차의 성질: 평균 편향(px)과 그 편향을 뺀 나머지
        r["track_bias_px"] = (tr - uv).mean(0).tolist()
        rows[name] = r
        print(name, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, (list, tuple)) else v) for k, v in r.items()}), flush=True)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
