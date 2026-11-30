"""Kalib(easycalib_demo.py 의 Kalib 클래스) 를 사람 클릭 없이 실행하고 참 w2c 와 비교.

원본과 다른 점 (나머지는 README 의 실행 인자 그대로: SpaTracker, PnP + refinement, RANSAC 없음, win_len 1, cut_off 300):
- PointDrawer 창 클릭 대신 click.json(첫 프레임의 FK + 참 카메라 투영, "oracle click") 을 추적 시작점으로.
- Grounded-SAM 전경 마스크 없음 (README 상 선택 사항).
- 화면 없는 서버: matplotlib.use("tkagg")·plt.show 무력화.
Kalib 폴더(/kalib)를 작업 디렉터리로 두고 실행 (설정 파일 상대 경로).
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.use = lambda *a, **k: None                       # easycalib_demo 의 tkagg 강제 무시
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())


def errors(T, T_gt):
    R = T[:3, :3] @ T_gt[:3, :3].T
    rot = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    c = -T[:3, :3].T @ T[:3, 3]
    c_gt = -T_gt[:3, :3].T @ T_gt[:3, 3]
    return float(rot), float(np.linalg.norm(c - c_gt) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="make_sequence.py 의 출력 상위 폴더 (frames/, click.json)")
    ap.add_argument("--cut_off", type=int, default=300)
    ap.add_argument("--win_len", type=int, default=1)
    ap.add_argument("--paper-eih", action="store_true",
                    help="논문 Sec. III-C/D: SQPnP, 정제·RANSAC 없음, 모든 프레임 한 창 (win_len 0); 코드의 ITERATIVE+정제 값도 같은 추적으로 함께 기록")
    a = ap.parse_args()

    import easycalib_demo as ed
    from easycalib.config.parse_demo_argument import parse_easycalib_default_args

    root = a.run / "frames"
    click = json.loads((a.run / "click.json").read_text())["click"]
    sys.argv = ["easycalib_demo.py", "--root_dir", str(root), "--caliberate_method", "pnp", "--pnp_refinement", "true",
                "--use_pnp_ransac", "false", "--has_gt", "--win_len", str(a.win_len), "--verbose", "--cut_off", str(a.cut_off),
                "--renderer_device_id", "0", "--tracking_device_id", "0", "--mask_inference_device_id", "0",
                "--keypoint_ids", "8", "--spatial_tracker_repo_path", str(Path.cwd() / "third_party/spatial_tracker")]
    if a.paper_eih:
        sys.argv[sys.argv.index("--pnp_refinement") + 1] = "false"
        sys.argv[sys.argv.index("--win_len") + 1] = "0"
        a.win_len = 0
    args = parse_easycalib_default_args(cli_input=True)
    if a.paper_eih:
        args.pnp_flag = cv2.SOLVEPNP_SQPNP

    class OracleKalib(ed.Kalib):
        def mask_end_effector_position(self, first_frame_path):
            self.end_effector_position = [list(map(float, c)) for c in click]
            return self.end_effector_position

    t0 = time.time()
    k = OracleKalib(args)
    done = k.preprocess(ed.SAVE_TAG)
    assert not done, f"이전 결과가 있음: {k.pnp_res_save_path} (지우고 다시)"
    t1 = time.time()
    k.kpt_tracking()
    t2 = time.time()
    k.run_caliberate_camera()
    t3 = time.time()

    res = pickle.load(open(k.pnp_res_save_path, "rb"))
    mats = np.asarray(res["pnp_transform_predicted_mats"])
    T_gt = np.asarray(json.loads((a.run / "sequence_meta.json").read_text())["w2c"])
    # 추적 오차 (참 투영 대비)
    tr = np.load(root / "Kalib/saved_frames_visibility/tracker_data/pred_tracks.npy")[0, :, 0]
    gt = np.array([json.loads(p.read_text())["objects"][0]["keypoints"][8]["projected_location"]
                   for p in sorted(root.glob("*.json"))])[: len(tr)]
    terr = np.linalg.norm(tr - gt, axis=1)
    win = len(tr) - a.win_len
    out = dict(
        frames_tracked=int(len(tr)), frames_per_pnp_window=int(win), n_windows=int(len(mats)),
        windows=[dict(zip(("rot_deg", "centre_mm"), errors(M, T_gt))) for M in mats],
        kalib_reported=dict(avg_trans_err=res["avg_trans_err"], avg_rot_err=res["avg_rot_err"], avg_reproj_px=res["avg_reprojection_err"]),
        track_err_px=dict(mean=float(terr.mean()), median=float(np.median(terr)), max=float(terr.max()), last=float(terr[-1])),
        seconds=dict(load=t1 - t0, tracking=t2 - t1, pnp=t3 - t2, total=t3 - t0),
        pred_w2c=mats[0].tolist(), true_w2c=T_gt.tolist(), click=click,
    )
    # 같은 추적으로 다른 PnP (참고): 공개 코드 기본(ITERATIVE + 정제, README win_len 1 의 첫 창), 논문(SQPnP, 전체)
    from easycalib.lib.geometric_vision import solve_pnp, rtvec_to_matrix
    P3 = np.array([json.loads(p.read_text())["objects"][0]["keypoints"][8]["location"] for p in sorted(root.glob("*.json"))])[: len(tr)]
    Kc = np.asarray(res["camera_K"])
    alt = {}
    for name, n, flag, ref in (("code_iterative_refined_win1", len(tr) - 1, cv2.SOLVEPNP_ITERATIVE, True),
                               ("paper_sqpnp_all", len(tr), cv2.SOLVEPNP_SQPNP, False)):
        ok, t_, q_, _ = solve_pnp(P3[:n].astype(np.float64), tr[:n].astype(np.float64), Kc.copy(), refinement=ref, method=flag)
        alt[name] = dict(zip(("rot_deg", "centre_mm"), errors(rtvec_to_matrix(t_, q_), T_gt))) if ok else None
    out["same_tracks_other_pnp"] = alt
    (a.run / "result.json").write_text(json.dumps(out, indent=1))
    w = out["windows"][0]
    print(f"RESULT rot {w['rot_deg']:.3f} deg, centre {w['centre_mm']:.1f} mm | frames {len(tr)} (PnP window {win}) | "
          f"track err px mean {terr.mean():.1f} max {terr.max():.1f} | {out['seconds']['total']:.0f} s | other PnP " +
          " ".join(f"{k} {v['rot_deg']:.2f}/{v['centre_mm']:.1f}" for k, v in alt.items() if v))


if __name__ == "__main__":
    main()
