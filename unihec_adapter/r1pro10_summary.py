"""r1pro10 (Kalib, R1 Pro 10 scenes) results: per camera rot_deg / centre_mm (the released PnP, first window), track error,
times; per group (EtH = head, EiH = left + right): SR (rot < 1 deg and centre < 10 mm; no estimate = failure), medians over
the successes and over all cameras (no estimate = inf).   python r1pro10_summary.py [OUT]"""
import json, re, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/data0/haebeom/RSS27/kalib/bench_r1pro10")
rows = []
for s in range(10):
    summ = (out / f"s{s}/summary.txt").read_text() if (out / f"s{s}/summary.txt").exists() else ""
    for c in ("head", "left", "right"):
        d = out / f"s{s}" / c
        row = dict(scene=s, camera=c, mode="EtH" if c == "head" else "EiH", rot_deg=float("inf"), centre_mm=float("inf"))
        m = re.search(rf"^s{s} {c} .*container (\d+) s \| sequence (\d+) s \| total (\d+) s", summ, re.M)
        if m:
            row.update(container_seconds=int(m.group(1)), sequence_seconds=int(m.group(2)), total_seconds=int(m.group(3)))
        if (d / "sequence_meta.json").exists():
            meta = json.loads((d / "sequence_meta.json").read_text())
            row.update(motion=meta.get("motion", "joint"), speeds=sorted({g["speed"] for g in meta.get("segments", [])}), point=meta["point"], visible_frac=meta["visible_frac"], image_extent_px=meta["track_px_extent"],
                       point_on_robot_mask_frac=meta.get("point_on_robot_mask_frac"))
        else:
            row["status"] = "no sequence (generator failed: adapter, not the method)"; rows.append(row); continue
        if not (d / "result.json").exists():
            row["status"] = "no estimate (Kalib failed)"; rows.append(row); continue
        r = json.loads((d / "result.json").read_text())
        w = r["windows"][0]; t = r["track_err_px"]
        row.update(status="ok", rot_deg=w["rot_deg"], centre_mm=w["centre_mm"], track_err_mean_px=t["mean"], track_err_max_px=t["max"],
                   frames_tracked=r["frames_tracked"], frames_pnp=r["frames_per_pnp_window"], kalib_seconds=r["seconds"]["total"],
                   tracking_seconds=r["seconds"]["tracking"], sqpnp_all=r["same_tracks_other_pnp"].get("paper_sqpnp_all"))
        row["success"] = bool(w["rot_deg"] < 1 and w["centre_mm"] < 10)
        rows.append(row)
summ = {}
for mode in ("EtH", "EiH"):
    g = [r for r in rows if r["mode"] == mode]
    ok = [r for r in g if r.get("success")]
    R, C = np.array([r["rot_deg"] for r in g]), np.array([r["centre_mm"] for r in g])
    est = [r for r in g if r.get("status") == "ok"]
    summ[mode] = dict(n=len(g), no_estimate=len(g) - len(est), success=len(ok), SR=len(ok) / len(g),
                      rot_median_success=float(np.median([r["rot_deg"] for r in ok])) if ok else None,
                      centre_median_success=float(np.median([r["centre_mm"] for r in ok])) if ok else None,
                      rot_median_all=float(np.median(R)), centre_median_all=float(np.median(C)),
                      track_err_mean_px_median=float(np.median([r["track_err_mean_px"] for r in est])) if est else None,
                      flipped_gt90deg=sum(r["rot_deg"] > 90 for r in est),
                      kalib_seconds_mean=float(np.mean([r["kalib_seconds"] for r in est])) if est else None,
                      container_seconds_mean=float(np.mean([r["container_seconds"] for r in est if "container_seconds" in r])) if est else None,
                      sequence_seconds_mean=float(np.mean([r["sequence_seconds"] for r in g if "sequence_seconds" in r])) if g else None)
(out / "results.json").write_text(json.dumps(dict(
    motion=sorted({r["motion"] for r in rows if "motion" in r}),
    setting="Kalib on R1 Pro (r1pro_d405 scene server), 301 frames (10 segments x 30; motion: see 'motion'), seed 0, surface points "
            "(head: left gripper surface; wrists: static-body surface on the ray to base_x_h0.20), oracle click, SpaTracker, released PnP "
            "(ITERATIVE + refinement, first window N-1), no mask, dq 0; success = rot < 1 deg and centre < 10 mm",
    per_camera=rows, summary=summ), indent=1))
for r in rows:
    if r.get("status") == "ok":
        sq = r["sqpnp_all"]
        print(f"s{r['scene']} {r['camera']:5s} {r['rot_deg']:8.3f} deg {r['centre_mm']:8.1f} mm {'OK ' if r['success'] else 'x  '}| track {r['track_err_mean_px']:5.1f}/{r['track_err_max_px']:6.1f} px | "
              f"vis {r['visible_frac']:.2f} | kalib {r['kalib_seconds']:.0f} s, seq {r.get('sequence_seconds', -1)} s | sqpnp {sq['rot_deg']:.2f}/{sq['centre_mm']:.1f}" if sq else "")
    else:
        print(f"s{r['scene']} {r['camera']:5s} {r.get('status')}")
print(json.dumps(summ, indent=1))
