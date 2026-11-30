"""그리퍼 몸체 표면 위의 추적점: 손(panda_link8) 축 위 점 a = (0, 0, --axis-z) 의 투영 화소에서 렌더 깊이로 되투영한
표면 점 (그 카메라에 보이는 앞면) -> 손 좌표로 고정. 같은 손 좌표 점을 모든 프레임에서 FK 로 따라감.
axis-z 0.01 m: 흰 link7 플랜지와 검은 Robotiq 커플링의 경계 바로 아래 (검은 원통 앞면, 경계 질감)."""
import base64
import io

import numpy as np
from PIL import Image

from make_sequence import links, post, project


def render_depth(scene, q, w2c=None, K=None):
    req = {"scene": scene, "q": [float(v) for v in q], "depth": True}
    if w2c is not None:
        req["w2c"] = np.asarray(w2c).tolist()
    if K is not None:
        req["K"] = np.asarray(K).tolist()
    r = post("render", req)
    d = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["depth"])))).astype(np.float64) / 1000
    m = np.asarray(Image.open(io.BytesIO(base64.b64decode(r["mask"])))) > 127
    return r, d, m


def pick(scene, q0, K, w2c, axis_z=0.01, hand="panda_link8"):
    """(손 좌표 표면 점, 화소, 깊이): 축 점의 투영 화소(정수)에서 깊이 되투영"""
    L = links(q0)
    a = (L[hand] @ np.array([0, 0, axis_z, 1.0]))[:3]
    uv, _ = project(K, w2c, a)
    u, v = int(round(uv[0])), int(round(uv[1]))
    _, d, m = render_depth(scene, q0)
    z = d[v, u]
    assert z > 0 and m[v, u], f"화소 ({u},{v}) 가 로봇 위가 아님"
    pc = z * np.linalg.inv(K) @ np.array([u, v, 1.0])
    pb = np.linalg.inv(w2c) @ np.append(pc, 1)
    ph = (np.linalg.inv(L[hand]) @ pb)[:3]
    return ph, (u, v), float(z)


def point_base(L, ph, hand="panda_link8"):
    return (L[hand] @ np.append(ph, 1))[:3]


def visible(d, K, w2c, p, tol=0.01):
    uv, z = project(K, w2c, p)
    u, v = int(round(uv[0])), int(round(uv[1]))
    H, W = d.shape
    if not (0 <= u < W and 0 <= v < H) or z <= 0:
        return False, uv, z
    patch = d[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
    return bool(np.any(np.abs(patch - z) < tol)), uv, z
