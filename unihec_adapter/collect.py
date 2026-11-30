"""설정별 결과 표: 카메라 -> rot/centre, 추적 오차 mean/max, 화면 범위, 프레임, Kalib 시간, 시퀀스 시간."""
import json, sys
from pathlib import Path
for spec in sys.argv[1:]:
    name, *dirs = spec.split("=")[0], *spec.split("=")[1].split(",")
    for d in dirs:
        d = Path(d)
        if not (d / "result.json").exists():
            print(name, d.name, "(없음)"); continue
        r = json.loads((d / "result.json").read_text()); m = json.loads((d / "sequence_meta.json").read_text())
        w = r["windows"][0]; t = r["track_err_px"]
        seq = m.get("search_seconds", 0) + m.get("render_seconds", 0)
        print(f"{name:10s} {d.name:6s} {w['rot_deg']:6.3f} deg {w['centre_mm']:7.1f} mm | track {t['mean']:4.1f}/{t['max']:5.1f} px | "
              f"extent {[round(x) for x in m['track_px_extent']]} | frames {r['frames_tracked']}/{r['frames_per_pnp_window']} | "
              f"kalib {r['seconds']['total']:.0f} s | seq {seq:.0f} s")
