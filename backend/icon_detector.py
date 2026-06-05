import os
from functools import lru_cache

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


ICON_LIBRARY = {
    "linkedin": os.path.join(BASE_DIR, "assets", "icons", "linkedin.png"),
    "facebook": os.path.join(BASE_DIR, "assets", "icons", "facebook.png"),
    "youtube": os.path.join(BASE_DIR, "assets", "icons", "youtube.png"),
    "x_twitter": os.path.join(BASE_DIR, "assets", "icons", "x.png"),
    "instagram": os.path.join(BASE_DIR, "assets", "icons", "instagram.png"),
    "whatsapp": os.path.join(BASE_DIR, "assets", "icons", "whatsapp.png"),
}


ICON_SIGNAL_MAP = {
    "linkedin": "social_presence",
    "facebook": "social_presence",
    "youtube": "social_presence",
    "instagram": "social_presence",
    "x_twitter": "social_presence",
    "whatsapp": "communication_accessibility",
}


def _to_gray(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if len(img_bgr.shape) == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def _safe_read_image(path: str) -> np.ndarray | None:
    try:
        if not os.path.isfile(path):
            return None
        data = cv2.imread(path, cv2.IMREAD_COLOR)
        return data
    except Exception:
        return None


@lru_cache(maxsize=128)
def _load_template_variants(name: str) -> dict[str, np.ndarray] | None:
    path = ICON_LIBRARY.get(name)
    if not path:
        return None
    img = _safe_read_image(path)
    if img is None:
        return None

    g = _to_gray(img)
    if g.size == 0:
        return None

    g = cv2.GaussianBlur(g, (3, 3), 0)
    inv = cv2.bitwise_not(g)
    edges = cv2.Canny(g, 60, 180)
    edges_inv = cv2.Canny(inv, 60, 180)
    return {"gray": g, "inv": inv, "edges": edges, "edges_inv": edges_inv}


def _best_template_score(
    crop_gray: np.ndarray,
    template_gray: np.ndarray,
    *,
    method: int,
    scales: list[float],
) -> float:
    if crop_gray.size == 0 or template_gray.size == 0:
        return 0.0
    ch, cw = crop_gray.shape[:2]
    th0, tw0 = template_gray.shape[:2]
    best = 0.0

    for s in scales:
        tw = max(8, int(round(tw0 * s)))
        th = max(8, int(round(th0 * s)))
        if tw > cw or th > ch:
            continue
        tmpl = cv2.resize(template_gray, (tw, th), interpolation=cv2.INTER_AREA)
        try:
            res = cv2.matchTemplate(crop_gray, tmpl, method)
        except Exception:
            continue
        _minv, maxv, _minl, _maxl = cv2.minMaxLoc(res)
        if float(maxv) > best:
            best = float(maxv)
    return float(best)


def detect_icons(
    image_crop_bgr: np.ndarray,
    *,
    threshold: float | None = None,
    scales: list[float] | None = None,
) -> list[str]:
    """
    Deterministic, lightweight icon/logo matcher.

    - grayscale matching
    - resize tolerant (multi-scale matchTemplate)
    - robust to light/dark backgrounds via edge matching + inverted template variants
    - threshold configurable (env ICON_MATCH_THRESHOLD, default 0.72)
    """
    thr = float(threshold) if threshold is not None else float(os.environ.get("ICON_MATCH_THRESHOLD") or 0.72)
    sc = scales or [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.45]

    crop_g = _to_gray(image_crop_bgr)
    if crop_g.size == 0:
        return []
    crop_g = cv2.GaussianBlur(crop_g, (3, 3), 0)
    crop_edges = cv2.Canny(crop_g, 60, 180)

    hits: list[str] = []
    for name in ICON_LIBRARY.keys():
        variants = _load_template_variants(name)
        if not variants:
            continue

        # Primary: edge correlation (background-robust).
        s1 = _best_template_score(crop_edges, variants["edges"], method=cv2.TM_CCOEFF_NORMED, scales=sc)
        s2 = _best_template_score(crop_edges, variants["edges_inv"], method=cv2.TM_CCOEFF_NORMED, scales=sc)
        best_edge = max(s1, s2)

        # Secondary: normalized gray correlation (helps when edges are weak).
        s3 = _best_template_score(crop_g, variants["gray"], method=cv2.TM_CCOEFF_NORMED, scales=sc)
        s4 = _best_template_score(crop_g, variants["inv"], method=cv2.TM_CCOEFF_NORMED, scales=sc)
        best_gray = max(s3, s4)

        best = max(best_edge, best_gray)
        if best >= thr:
            hits.append(name)

    return sorted(set(hits))


def icon_signals(icon_names: list[str]) -> list[str]:
    out: list[str] = []
    for n in icon_names or []:
        sig = ICON_SIGNAL_MAP.get(n)
        if sig:
            out.append(sig)
    # de-dupe preserve order
    deduped: list[str] = []
    for s in out:
        if s not in deduped:
            deduped.append(s)
    return deduped

