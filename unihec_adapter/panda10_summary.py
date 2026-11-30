"""panda10 결과 모으기: 카메라별 JSON (rot_deg, centre_mm, 추적 오차 mean/max, 프레임, Kalib 시간, 시퀀스 시간) + EtH / EiH 평균."""
import json, re, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/data0/haebeom/RSS27/kalib/panda10")
log = (out / "log.txt").read_text() if (out / "log.txt").exists() else ""
rows, issues = [], []
for s in range(10):
    R = out / f"s{s}"
    seqt = {}
    m = re.search(rf"^s{s} sequences: eth (\d+) s, wrist (\d+) s", log, re.M)
    if m:
        seqt = dict(eth_all3=int(m.group(1)), wrist=int(m.group(2)))
    for c in ("cam0", "cam1", "cam2", "wrist"):
        d = R / c
        row = dict(scene=s, camera=c, mode="EiH" if c == "wrist" else "EtH")
        if not (d / "sequence_meta.json").exists():
            row["status"] = "no sequence (generator failed)"; issues.append(f"s{s} {c}: no valid motion"); rows.append(row); continue
        meta = json.loads((d / "sequence_meta.json").read_text())
        row.update(sequence_seconds=meta.get("search_seconds", 0) + meta.get("render_seconds", 0), visible_frac=meta.get("visible_frac"),
                   image_extent_px=meta.get("track_px_extent"),
                   speeds=sorted({g.get("speed") for g in meta.get("segments", []) if g.get("speed")}))
        if not (d / "result.json").exists():
            row["status"] = "kalib failed"; issues.append(f"s{s} {c}: Kalib failed"); rows.append(row); continue
        r = json.loads((d / "result.json").read_text())
        w = r["windows"][0]; t = r["track_err_px"]
        row.update(status="ok", rot_deg=w["rot_deg"], centre_mm=w["centre_mm"], track_err_mean_px=t["mean"], track_err_max_px=t["max"],
                   frames_tracked=r["frames_tracked"], frames_pnp=r["frames_per_pnp_window"], kalib_seconds=r["seconds"]["total"])
        if t["max"] > 50:
            issues.append(f"s{s} {c}: tracking slip (max {t['max']:.0f} px, mean {t['mean']:.1f})")
        rows.append(row)
summ = {}
for mode in ("EtH", "EiH"):
    ok = [r for r in rows if r["mode"] == mode and r.get("status") == "ok"]
    if ok:
        R_, C_ = np.array([r["rot_deg"] for r in ok]), np.array([r["centre_mm"] for r in ok])
        summ[mode] = dict(n=len(ok), rot_mean=float(R_.mean()), rot_median=float(np.median(R_)), centre_mean=float(C_.mean()),
                          centre_median=float(np.median(C_)), track_err_mean_px=float(np.mean([r["track_err_mean_px"] for r in ok])),
                          kalib_seconds_mean=float(np.mean([r["kalib_seconds"] for r in ok])),
                          sequence_seconds_mean=float(np.mean([r["sequence_seconds"] for r in ok])))
(out / "results.json").write_text(json.dumps(dict(setting="(a): EtH coupling surface point + paper motion 0.45 m/s (fallback 0.3/0.2), +-0.6 m, "
                                                   "10 segments x 30 frames; wrist base surface point z 0.01 m, same motion rule; released PnP "
                                                   "(ITERATIVE+refinement, first window N-1); oracle click; dq 0", per_camera=rows,
                                              summary=summ, issues=issues), indent=1))
for r in rows:
    if r.get("status") == "ok":
        print(f"s{r['scene']} {r['camera']:5s} {r['rot_deg']:7.3f} deg {r['centre_mm']:7.1f} mm | track {r['track_err_mean_px']:5.1f}/{r['track_err_max_px']:6.1f} px | "
              f"frames {r['frames_tracked']}/{r['frames_pnp']} | kalib {r['kalib_seconds']:.0f} s | seq {r['sequence_seconds']:.0f} s")
    else:
        print(f"s{r['scene']} {r['camera']:5s} {r.get('status')}")
print(json.dumps(summ, indent=1)); print("issues:", issues)
