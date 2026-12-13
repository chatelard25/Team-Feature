"""Browser copy of the 20 scalar features in features_v2.py (numpy + OpenCV only).
The GLCM part is re-written in numpy so the page does not need scikit-image;
it gives the same numbers as skimage.feature.graycomatrix / graycoprops."""
import json
import cv2
import numpy as np

SIZE = 256


def glcm_props(q, levels=8, d=2):
    out = {"glcm_contrast": [], "glcm_homogeneity": [], "glcm_energy": [], "glcm_correlation": []}
    q = np.asarray(q, dtype=np.intp)  # native int size: 32-bit in the browser, 64-bit on a PC
    h, w = q.shape
    i, j = np.ogrid[:levels, :levels]
    for ang in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        dr, dc = int(round(np.sin(ang) * d)), int(round(np.cos(ang) * d))
        r0, r1 = max(0, -dr), min(h, h - dr)
        c0, c1 = max(0, -dc), min(w, w - dc)
        a = q[r0:r1, c0:c1].ravel(); b = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc].ravel()
        P = np.bincount((a * levels + b).astype(np.intp), minlength=levels * levels).reshape(levels, levels).astype(float)
        P = P + P.T
        P /= P.sum()
        out["glcm_contrast"].append((P * (i - j) ** 2).sum())
        out["glcm_homogeneity"].append((P / (1.0 + (i - j) ** 2)).sum())
        out["glcm_energy"].append(np.sqrt((P ** 2).sum()))
        mi = (i * P).sum(); mj = (j * P).sum()
        si = np.sqrt((P * (i - mi) ** 2).sum()); sj = np.sqrt((P * (j - mj) ** 2).sum())
        out["glcm_correlation"].append(1.0 if si < 1e-15 or sj < 1e-15 else (P * (i - mi) * (j - mj)).sum() / (si * sj))
    return {k: float(np.mean(v)) for k, v in out.items()}


def resize_long(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def vanishing_point(lines, shape):
    """Strength of one dominant vanishing point.
    Only oblique lines (not near horizontal/vertical) can recede to a point.
    vp_strength      : length of lines pointing at the best point / length of all long lines
    vp_oblique_share : same, divided by oblique-line length only
    vp_center_dist   : distance of the point from image centre / image diagonal (capped at 2)
    vp_inside        : 1 if the point lies inside the frame"""
    h, w = shape
    out = dict(vp_strength=0.0, vp_oblique_share=0.0, vp_center_dist=2.0, vp_inside=0.0)
    if len(lines) == 0:
        return out
    d = lines[:, 2:] - lines[:, :2]
    lens = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    obl = ((ang > 10) & (ang < 80)) | ((ang > 100) & (ang < 170))
    if obl.sum() < 2:
        return out
    L, D, lens_o = lines[obl], d[obl], lens[obl]
    order = np.argsort(-lens_o)[:40]
    L, D, lens_o = L[order], D[order], lens_o[order]
    mid = (L[:, :2] + L[:, 2:]) / 2
    u = D / lens_o[:, None]

    cands = []
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            A = np.array([D[i], -D[j]]).T
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            t = np.linalg.solve(A, L[j, :2] - L[i, :2])
            p = L[i, :2] + t[0] * D[i]
            if -2 * w < p[0] < 3 * w and -2 * h < p[1] < 3 * h:
                cands.append(p)
    if not cands:
        return out
    cands = np.array(cands)
    # consistency: angle between each line and the direction (midpoint -> candidate)
    v = cands[:, None, :] - mid[None, :, :]
    vn = v / (np.linalg.norm(v, axis=2, keepdims=True) + 1e-9)
    cosang = np.abs((vn * u[None]).sum(axis=2))
    support = (cosang > np.cos(np.radians(3))) * lens_o[None]
    score = support.sum(axis=1)
    k = score.argmax()
    p = cands[k]
    out["vp_strength"] = score[k] / lens.sum()
    out["vp_oblique_share"] = score[k] / lens_o.sum()
    out["vp_center_dist"] = min(np.hypot(p[0] - w / 2, p[1] - h / 2) / np.hypot(w, h), 2.0)
    out["vp_inside"] = float(0 <= p[0] < w and 0 <= p[1] < h)
    return out


def scalar_features(img_full):
    img = resize_long(img_full, SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)   # brightness-normalised
    gf = g.astype(float) / 255
    labi = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    L = labi[..., 0] * 100 / 255
    a, b = labi[..., 1] - 128, labi[..., 2] - 128
    f = {"B_Lmean": L.mean(), "B_Lstd": L.std(), "B_dark": (L < 25).mean()}

    med = np.median(g)
    edges = cv2.Canny(g, 0.66 * med, 1.33 * med)
    f["edge_density"] = (edges > 0).mean()
    gx, gy = cv2.Sobel(gf, cv2.CV_64F, 1, 0), cv2.Sobel(gf, cv2.CV_64F, 0, 1)
    mag, ang = np.hypot(gx, gy), (np.degrees(np.arctan2(gy, gx)) % 180)
    strong = mag > np.percentile(mag, 75)
    hv = ((ang < 10) | (ang > 170) | ((ang > 80) & (ang < 100))) & strong
    f["hv_edge_ratio"] = hv.sum() / (strong.sum() + 1e-9)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=SIZE // 10, maxLineGap=4)
    lines = np.zeros((0, 4)) if lines is None else lines.reshape(-1, 4).astype(float)
    f["long_line_len"] = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]).sum() / SIZE
    f.update(vanishing_point(lines, gf.shape))

    k = 16
    hh, ww = (gf.shape[0] // k) * k, (gf.shape[1] // k) * k
    blocks = gf[:hh, :ww].reshape(hh // k, k, ww // k, k).std(axis=(1, 3))
    f["flat_block_share"] = (blocks < 0.04).mean()

    F = np.abs(np.fft.fft2(gf - gf.mean())) ** 2
    ac = np.fft.fftshift(np.real(np.fft.ifft2(F)))
    ac = ac / ac.max()
    cy, cx = np.array(ac.shape) // 2
    yy, xx = np.ogrid[:ac.shape[0], :ac.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    f["repetition_peak"] = ac[r > 8].max()
    Fs = np.fft.fftshift(F)
    f["highfreq_ratio"] = Fs[r > min(cy, cx) / 2].sum() / Fs.sum()

    h, w = gf.shape
    c = (slice(h // 3, 2 * h // 3), slice(w // 3, 2 * w // 3))
    f["center_L_minus_all"] = L[c].mean() - L.mean()

    q = (g // 32).astype(np.intp)
    f.update(glcm_props(q))

    rg = img[..., 2].astype(float) - img[..., 1]
    yb = 0.5 * (img[..., 2].astype(float) + img[..., 1]) - img[..., 0]
    f["colorfulness"] = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    f["chroma_spread"] = np.hypot(a.std(), b.std())
    return f




MODEL = None


def load_model(text):
    global MODEL
    MODEL = json.loads(text)
    for k in ("mean", "scale", "sv", "coef"):
        MODEL[k] = np.array(MODEL[k], float)


def predict_rgba(buf, w, h):
    """buf: RGBA bytes from a browser canvas. Returns score, class and a few feature percentiles."""
    data = buf.to_py() if hasattr(buf, "to_py") else buf
    rgba = np.frombuffer(data, np.uint8).reshape(h, w, 4)
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    return predict_bgr(bgr)


def predict_bgr(bgr):
    f = scalar_features(bgr)
    x = np.array([f[c] for c in MODEL["cols"]], float)
    z = (x - MODEL["mean"]) / MODEL["scale"]
    k = np.exp(-MODEL["gamma"] * ((MODEL["sv"] - z) ** 2).sum(1))
    score = float(k @ MODEL["coef"] + MODEL["intercept"])
    cls = int(np.digitize(score, MODEL["cuts"]))
    pct = {c: float(np.searchsorted(MODEL["ref"][c], f[c]) / len(MODEL["ref"][c])) for c in MODEL["ref"]}
    return json.dumps({"score": score, "cls": ["Low", "Mid", "High"][cls], "pct": pct, "cuts": list(MODEL["cuts"])})
