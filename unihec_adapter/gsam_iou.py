"""Grounded-SAM ("robot arm", SAM1 서버 :8767 /ground) 첫 프레임 마스크 vs 렌더 참 로봇 마스크 IoU (Kalib --use_segm_mask 대용 확인)."""
import base64, io, json, sys, urllib.request
import numpy as np
from PIL import Image
import make_sequence


def b64png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return base64.b64encode(b.getvalue()).decode()


def ground(img, url="http://127.0.0.1:8767", text="robot arm"):
    body = json.dumps({"image": b64png(img), "text": text, "union": False}).encode()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/ground", data=body, headers={"Content-Type": "application/json"}), timeout=300).read())
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127


for spec in sys.argv[1:]:
    name, d, sid = spec.split("=")[0], spec.split("=")[1], int(spec.split("=")[2])
    o = json.load(open(f"{d}/frames/000000.json"))["objects"][0]
    img = np.asarray(Image.open(f"{d}/frames/000000.png").convert("RGB"))
    meta = json.load(open(f"{d}/sequence_meta.json"))
    req = {"scene": sid, "q": o["joint_positions"][:7]}
    if name == "wrist":
        import make_sequence_eih as E
        L = make_sequence.links(np.asarray(o["joint_positions"][:7]))
        Tbc = L["panda_link7"] @ E.urdf_fixed(E.URDF, "panda_joint8") @ E.urdf_fixed(E.URDF, "zed_left_optical_frame_joint")
        req.update(w2c=np.linalg.inv(Tbc).tolist(), K=o["camera_intrinsics"])
    r = make_sequence.post("render", req)
    gt = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127
    m = ground(img)
    print(name, "IoU", round(float((m & gt).sum() / max((m | gt).sum(), 1)), 3), "gsam px", int(m.sum()), "true px", int(gt.sum()))
