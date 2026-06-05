import io
import os
from dataclasses import dataclass

import cv2
import numpy as np


def _ensure_vendor_native_dll_paths():
    """
    When running from `vendor/` on Windows, some wheels (notably SciPy) ship
    dependent DLLs in sibling `*.libs` directories that may not be on the DLL
    search path. Add them if present before importing those packages.
    """
    try:
        if os.name != "nt":
            return
        here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(here)
        vendor_dir = os.path.join(repo_root, "vendor")
        for dll_dir_name in ("scipy.libs", "numpy.libs"):
            dll_dir = os.path.join(vendor_dir, dll_dir_name)
            if os.path.isdir(dll_dir):
                os.add_dll_directory(dll_dir)
    except Exception:
        return


_ensure_vendor_native_dll_paths()

try:
    # Optional: if SciPy native deps are available, use skimage's SSIM.
    from skimage.metrics import structural_similarity as ssim  # type: ignore
except Exception:  # pragma: no cover
    # In this repo we run from `vendor/` and some environments lack SciPy DLL deps.
    # The mock macro extractor has a pure-cv2/numpy SSIM fallback.
    ssim = None

# When False, sub-regions are used only internally (not returned).
# Keeping this False reduces UI noise from fragmented children. If you want
# more granular OCR targeting, flip to True.
RETURN_SUB_REGIONS = False


@dataclass(frozen=True)
class DiffRegion:
    idx: int
    level: str  # "primary" | "sub"
    kind: str  # "macro" | "micro"
    parent_idx: int | None
    x: int
    y: int
    w: int
    h: int
    area: int
    changed_pixels: int
    changed_ratio: float
    original_crop_bgr: np.ndarray
    altered_crop_bgr: np.ndarray


def _decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return img


def _resize_to_match(reference: np.ndarray, img: np.ndarray) -> np.ndarray:
    if reference.shape[:2] == img.shape[:2]:
        return img
    return cv2.resize(img, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA)


def _align_images_orb(reference_bgr: np.ndarray, moving_bgr: np.ndarray) -> np.ndarray:
    """
    ORB feature-based alignment as a fallback when ECC fails.
    Returns moving aligned into reference frame (homography warp).
    """
    ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    mov_gray = cv2.cvtColor(moving_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(4000)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(mov_gray, None)
    if des1 is None or des2 is None:
        return moving_bgr

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    if not matches:
        return moving_bgr

    matches = sorted(matches, key=lambda m: m.distance)[:300]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    if H is None:
        return moving_bgr

    h, w = reference_bgr.shape[:2]
    return cv2.warpPerspective(moving_bgr, H, (w, h), flags=cv2.INTER_LINEAR)


def align_images(reference_bgr: np.ndarray, moving_bgr: np.ndarray) -> np.ndarray:
    """
    Align moving image into reference coordinates.
    Uses ECC (affine) first, ORB homography as fallback.
    """
    reference_bgr = reference_bgr.copy()
    moving_bgr = moving_bgr.copy()

    ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mov_gray = cv2.cvtColor(moving_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    warp_mode = cv2.MOTION_AFFINE
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 3000, 1e-6)

    try:
        cv2.findTransformECC(ref_gray, mov_gray, warp_matrix, warp_mode, criteria)
        h, w = reference_bgr.shape[:2]
        return cv2.warpAffine(
            moving_bgr,
            warp_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return _align_images_orb(reference_bgr, moving_bgr)


def _to_gray_blur(bgr: np.ndarray, ksize: int = 3) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if ksize > 0:
        g = cv2.GaussianBlur(g, (ksize, ksize), 0)
    return g


def _mask_ssim(original_bgr: np.ndarray, altered_bgr: np.ndarray) -> np.ndarray:
    """
    SSIM-based mask (good for subtle UI changes). Returns uint8 mask in [0,255].
    Falls back to zeros if skimage isn't available.
    """
    if ssim is None:
        return np.zeros(original_bgr.shape[:2], dtype=np.uint8)
    g1 = _to_gray_blur(original_bgr, 3)
    g2 = _to_gray_blur(altered_bgr, 3)
    _score, diff = ssim(g1, g2, full=True)
    diff_u8 = (diff * 255).astype("uint8")
    # invert: low similarity => high change
    mask = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    return mask


def _mask_absdiff(original_bgr: np.ndarray, altered_bgr: np.ndarray) -> np.ndarray:
    """Grayscale absdiff mask (good for text removals)."""
    g1 = _to_gray_blur(original_bgr, 0)
    g2 = _to_gray_blur(altered_bgr, 0)
    delta = cv2.absdiff(g1, g2)
    # lower threshold than OTSU to keep thin anti-aliased glyph changes
    mask = cv2.threshold(delta, 18, 255, cv2.THRESH_BINARY)[1]
    return mask


def _mask_edges(original_bgr: np.ndarray, altered_bgr: np.ndarray) -> np.ndarray:
    """
    Edge-difference mask to preserve thin typography/CTA labels.
    Edge diffs survive anti-aliasing better than raw pixel diffs.
    """
    g1 = _to_gray_blur(original_bgr, 3)
    g2 = _to_gray_blur(altered_bgr, 3)
    e1 = cv2.Canny(g1, 60, 180)
    e2 = cv2.Canny(g2, 60, 180)
    ed = cv2.bitwise_xor(e1, e2)
    return ed


def _mask_mock_ssim_edge_threshold(
    original_bgr: np.ndarray,
    altered_bgr: np.ndarray,
    *,
    diff_threshold: int = 40,
    morph_kernel_size: int = 25,
) -> np.ndarray:
    """
    Replicates the mock engine's mask:
      - grayscale + gaussian blur (5x5)
      - SSIM diff inverted
      - edge diff (Canny 80/200)
      - combine weighted (0.75 SSIM, 0.25 edge)
      - binary threshold at DIFF_THRESHOLD
      - morphology close with large kernel (KxK), iterations=2
      - erode(1), dilate(2)
    Returns uint8 mask in {0,255}.
    """
    def _ssim_full_diff_u8(a_u8: np.ndarray, b_u8: np.ndarray) -> np.ndarray:
        """
        Returns inverted SSIM diff as uint8, similar to:
          _, diff = skimage.ssim(..., full=True)
          diff_u8 = (diff*255).astype(uint8); diff_u8 = bitwise_not(diff_u8)
        Implemented without skimage to keep dependencies minimal.
        """
        if ssim is not None:
            _score, diff = ssim(a_u8, b_u8, full=True)
            diff_u8 = (diff * 255).astype("uint8")
            return cv2.bitwise_not(diff_u8)

        # Fallback SSIM implementation (windowed, gaussian).
        # Based on standard SSIM formulation; returns a per-pixel map.
        a = a_u8.astype(np.float32)
        b = b_u8.astype(np.float32)
        # Parameters commonly used in SSIM implementations.
        k1, k2 = 0.01, 0.03
        L = 255.0
        c1 = (k1 * L) ** 2
        c2 = (k2 * L) ** 2

        mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2

        # SSIM map
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / (den + 1e-6)
        ssim_map = np.clip(ssim_map, 0.0, 1.0)

        diff_u8 = (ssim_map * 255.0).astype(np.uint8)
        return cv2.bitwise_not(diff_u8)

    g1 = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(altered_bgr, cv2.COLOR_BGR2GRAY)

    g1_blur = cv2.GaussianBlur(g1, (5, 5), 0)
    g2_blur = cv2.GaussianBlur(g2, (5, 5), 0)

    diff_u8 = _ssim_full_diff_u8(g1_blur, g2_blur)

    edges1 = cv2.Canny(g1_blur, 80, 200)
    edges2 = cv2.Canny(g2_blur, 80, 200)
    edge_diff = cv2.absdiff(edges1, edges2)

    combined = cv2.addWeighted(diff_u8, 0.75, edge_diff, 0.25, 0)

    _t, thresh = cv2.threshold(combined, int(diff_threshold), 255, cv2.THRESH_BINARY)

    kernel = np.ones((int(morph_kernel_size), int(morph_kernel_size)), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    thresh = cv2.erode(thresh, None, iterations=1)
    thresh = cv2.dilate(thresh, None, iterations=2)
    return thresh


def _extract_mock_regions_from_mask(
    thresh_mask_u8: np.ndarray,
    *,
    min_contour_area: int = 80,
    min_dim: int = 8,
    min_density: float = 0.12,
) -> list[dict]:
    """
    Replicates the mock engine's contour→bbox extraction + filters.
    Returns list of dicts with bbox + center + density.
    """
    contours, _hier = cv2.findContours(thresh_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[dict] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < float(min_contour_area):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < int(min_dim) or h < int(min_dim):
            continue

        roi = thresh_mask_u8[y : y + h, x : x + w]
        changed_pixels = int(cv2.countNonZero(roi))
        box_area = int(w * h)
        density = float(changed_pixels / float(box_area)) if box_area > 0 else 0.0
        if density < float(min_density):
            continue

        aspect_ratio = float(max(w / float(h), h / float(w))) if (w > 0 and h > 0) else 999.0
        if aspect_ratio > 15.0 and area < 500.0:
            continue

        cx = int(x + w // 2)
        cy = int(y + h // 2)
        regions.append(
            {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "cx": cx,
                "cy": cy,
                "density": float(density),
                "changed_pixels": int(changed_pixels),
            }
        )
    return regions


def _cluster_points_eps(points: list[tuple[int, int]], eps: float) -> list[int]:
    """
    DBSCAN equivalent when min_samples=1:
    - Every point is a core point.
    - Clusters are connected components in a graph where edges exist
      between points with distance <= eps.
    Returns a label per point (0..k-1).
    """
    n = len(points)
    if n == 0:
        return []
    eps2 = float(eps) * float(eps)
    labels = [-1] * n
    cluster_id = 0

    for i in range(n):
        if labels[i] != -1:
            continue
        # BFS/DFS
        stack = [i]
        labels[i] = cluster_id
        while stack:
            cur = stack.pop()
            x1, y1 = points[cur]
            for j in range(n):
                if labels[j] != -1:
                    continue
                x2, y2 = points[j]
                dx = float(x1 - x2)
                dy = float(y1 - y2)
                if (dx * dx + dy * dy) <= eps2:
                    labels[j] = cluster_id
                    stack.append(j)
        cluster_id += 1

    return labels


def _merge_clustered_mock_regions(regions: list[dict], *, eps: int = 120) -> list[dict]:
    """
    Replicates mock engine clustering + merge-to-bounding-rect.
    """
    if not regions:
        return []
    points = [(int(r["cx"]), int(r["cy"])) for r in regions]
    labels = _cluster_points_eps(points, float(eps))
    merged: list[dict] = []
    for lab in sorted(set(labels)):
        idxs = [i for i, l in enumerate(labels) if l == lab]
        cluster = [regions[i] for i in idxs]
        min_x = min(r["x"] for r in cluster)
        min_y = min(r["y"] for r in cluster)
        max_x = max(r["x"] + r["w"] for r in cluster)
        max_y = max(r["y"] + r["h"] for r in cluster)
        merged.append(
            {
                "x": int(min_x),
                "y": int(min_y),
                "w": int(max_x - min_x),
                "h": int(max_y - min_y),
                "count": int(len(cluster)),
                "changed_pixels": int(sum(int(r.get("changed_pixels", 0)) for r in cluster)),
                "density": float(max(float(r.get("density", 0.0)) for r in cluster)),
            }
        )
    return merged


def _mask_lab(original_bgr: np.ndarray, altered_bgr: np.ndarray) -> np.ndarray:
    """
    LAB color-space distance mask. Helps catch subtle color/contrast removals
    (e.g., disabled/hidden labels) that grayscale can miss.
    """
    # Use float math to avoid int overflow that can produce NaNs and runtime warnings.
    lab1 = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(altered_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = lab1 - lab2
    dist = np.sqrt(np.sum(d * d, axis=2))
    dist_u8 = np.clip(dist, 0.0, 255.0).astype(np.uint8)
    # low-ish threshold to keep subtle text/background differences
    mask = cv2.threshold(dist_u8, 22, 255, cv2.THRESH_BINARY)[1]
    return mask


def _mask_binary_shape_difference(original_bgr: np.ndarray, altered_bgr: np.ndarray) -> np.ndarray:
    g1 = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(altered_bgr, cv2.COLOR_BGR2GRAY)

    t1 = cv2.adaptiveThreshold(
        g1,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    t2 = cv2.adaptiveThreshold(
        g2,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )

    mask = cv2.bitwise_xor(t1, t2)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _morphology_ui(mask_u8: np.ndarray) -> np.ndarray:
    """
    UI screenshot morphology:
    - NO MORPH_OPEN (erosion destroys thin text strokes)
    - Use CLOSE to fill holes
    - Use controlled dilations to connect glyphs into phrases and small icons into a single component
    """
    m = mask_u8.copy()
    # Conservative close: fill tiny holes without turning nearby UI objects into one blob.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    # Text grouping: horizontal dilation connects characters into a single CC.
    # Keep this conservative to avoid merging unrelated micro-diffs into long bars.
    text_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    m_text = cv2.dilate(m, text_kernel, iterations=1)

    # Icon/button grouping: square kernel connects small blocks.
    icon_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    m_icon = cv2.dilate(m, icon_kernel, iterations=1)

    return cv2.bitwise_or(m_text, m_icon)


def _fuse_masks(masks: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Combine multiple change masks into one fused mask.
    Returns (fused_binary_mask, normalized_component_masks).
    """
    w = weights or {
        "ssim": 1.0,
        "abs": 1.0,
        "edge": 1.2,
        "lab": 0.8,
        "shape": 1.6,
    }
    h, wi = next(iter(masks.values())).shape[:2]
    acc = np.zeros((h, wi), dtype=np.float32)
    normed: dict[str, np.ndarray] = {}

    for name, m in masks.items():
        m01 = (m.astype(np.float32) / 255.0)
        normed[name] = (m01 * 255).astype(np.uint8)
        acc += m01 * float(w.get(name, 1.0))

    acc = np.clip(acc, 0.0, 1.0)
    acc_u8 = (acc * 255).astype(np.uint8)

    # Use fixed threshold instead of OTSU to avoid noise amplification
    fused = cv2.threshold(acc_u8, 110, 255, cv2.THRESH_BINARY)[1]

    # Require at least 2 signals to agree (reduces anti-aliasing/font-render noise)
    agreement = (
        (masks["ssim"] > 0).astype(np.uint8)
        + (masks["abs"] > 0).astype(np.uint8)
        + (masks["edge"] > 0).astype(np.uint8)
        + (masks["lab"] > 0).astype(np.uint8)
        + (masks["shape"] > 0).astype(np.uint8)
    )
    agreement_mask_strict = (agreement >= 2).astype(np.uint8) * 255
    fused_strict = cv2.bitwise_and(fused, agreement_mask_strict)

    # Region-specific agreement for tiny icons/glyphs:
    # Allow shape OR edge alone (agreement>=1) but only for micro-sized CCs.
    micro_seed = cv2.bitwise_and(
        fused,
        ((agreement >= 1) & ((masks["shape"] > 0) | (masks["edge"] > 0))).astype(np.uint8) * 255,
    )
    num2, _labels2, stats2, _ = cv2.connectedComponentsWithStats(micro_seed, connectivity=8)
    micro_only = np.zeros_like(micro_seed)
    for j in range(1, num2):
        x, y, bw, bh, _area = stats2[j]
        bbox_area = int(bw * bh)
        if bbox_area >= 2500:
            continue
        micro_only[y : y + bh, x : x + bw] = cv2.bitwise_or(
            micro_only[y : y + bh, x : x + bw],
            (_labels2[y : y + bh, x : x + bw] == j).astype(np.uint8) * 255,
        )

    # Preserve micro islands across morphology: do NOT let grouping/closing erase them.
    fused_macro = _morphology_ui(fused_strict)
    fused = cv2.bitwise_or(fused_macro, micro_only)
    return fused, normed


def _compute_diff_mask_multi(original_bgr: np.ndarray, altered_aligned_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Multi-signal UI regression mask:
      - SSIM
      - absdiff
      - edge diff
      - LAB diff
    Fused with morphology optimized for text/icon preservation.
    """
    masks = {
        "ssim": _mask_ssim(original_bgr, altered_aligned_bgr),
        "abs": _mask_absdiff(original_bgr, altered_aligned_bgr),
        "edge": _mask_edges(original_bgr, altered_aligned_bgr),
        "lab": _mask_lab(original_bgr, altered_aligned_bgr),
        "shape": _mask_binary_shape_difference(original_bgr, altered_aligned_bgr),
    }
    fused, parts = _fuse_masks(masks)
    return fused, parts


def _is_low_information(bgr: np.ndarray, std_threshold: float = 10.0) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) < std_threshold


def _find_sub_regions(orig_crop_bgr: np.ndarray, alt_crop_bgr: np.ndarray, min_sub_area: int = 1500) -> list[tuple[int, int, int, int]]:
    """
    Find sub-region boxes (local to the given crops) for finer OCR targeting.
    Uses absdiff thresholding; tuned to capture CTA/terms text inside larger blocks.
    """
    gray1 = cv2.cvtColor(orig_crop_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(alt_crop_bgr, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(gray1, gray2)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sub_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if (w * h) >= min_sub_area and w >= 12 and h >= 12:
            sub_boxes.append((x, y, w, h))

    # Merge fragmented sub boxes within the primary crop.
    sub_boxes = _merge_boxes(sub_boxes, max_gap=12)
    return sub_boxes


def _merge_boxes(boxes: list[tuple[int, int, int, int]], max_gap: int = 18) -> list[tuple[int, int, int, int]]:
    """
    Merge spatially close boxes (treat fragmented diff pieces as one region).
    max_gap is the allowed separation between boxes to merge.
    """
    if not boxes:
        return []

    def expanded(b, gap: int):
        x, y, w, h = b
        return (x - gap, y - gap, x + w + gap, y + h + gap)

    merged = []
    for b in sorted(boxes, key=lambda t: (t[1], t[0])):  # top-to-bottom, left-to-right
        did_merge = False
        for i, m in enumerate(merged):
            mx, my, mw, mh = m
            # do not merge tiny isolated UI elements too aggressively
            small_a = (b[2] * b[3]) < 2500
            small_b = (m[2] * m[3]) < 2500

            if small_a and small_b:
                local_gap = 6
            else:
                local_gap = max_gap

            bx1, by1, bx2, by2 = expanded(b, local_gap)
            mx1, my1, mx2, my2 = expanded(m, local_gap)
            # intersection test on expanded boxes
            if not (bx2 < mx1 or bx1 > mx2 or by2 < my1 or by1 > my2):
                nx1 = min(mx, b[0])
                ny1 = min(my, b[1])
                nx2 = max(mx + mw, b[0] + b[2])
                ny2 = max(my + mh, b[1] + b[3])
                merged[i] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                did_merge = True
                break
        if not did_merge:
            merged.append(b)

    # second pass to converge
    changed = True
    while changed:
        changed = False
        out = []
        for b in merged:
            placed = False
            for i, m in enumerate(out):
                # do not merge tiny isolated UI elements too aggressively
                small_a = (b[2] * b[3]) < 2500
                small_b = (m[2] * m[3]) < 2500

                if small_a and small_b:
                    local_gap = 6
                else:
                    local_gap = max_gap

                bx1, by1, bx2, by2 = expanded(b, local_gap)
                mx1, my1, mx2, my2 = expanded(m, local_gap)
                if not (bx2 < mx1 or bx1 > mx2 or by2 < my1 or by1 > my2):
                    nx1 = min(m[0], b[0])
                    ny1 = min(m[1], b[1])
                    nx2 = max(m[0] + m[2], b[0] + b[2])
                    ny2 = max(m[1] + m[3], b[1] + b[3])
                    out[i] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                    placed = True
                    changed = True
                    break
            if not placed:
                out.append(b)
        merged = out

    return merged


def _merge_box_metas(
    boxes: list[dict],
    *,
    max_gap: int = 18,
) -> list[dict]:
    """
    Merge ONLY macro boxes with each other.
    Never merges micro↔macro or micro↔micro (preserve semantic micro visibility).
    Expects each item to be: {"box": (x,y,w,h), "kind": "micro"|"macro", ...}
    Returns a new list of dicts with merged macro boxes.
    """
    if not boxes:
        return []

    macros: list[dict] = [b for b in boxes if b.get("kind") == "macro"]
    micros: list[dict] = [b for b in boxes if b.get("kind") == "micro"]

    def _area(b: tuple[int, int, int, int]) -> int:
        return int(b[2] * b[3])

    def _aspect(b: tuple[int, int, int, int]) -> float:
        return float(b[2] / float(b[3])) if b[3] > 0 else 0.0

    def _expanded(b: tuple[int, int, int, int], gap: int) -> tuple[int, int, int, int]:
        x, y, w, h = b
        return (x - gap, y - gap, x + w + gap, y + h + gap)

    def _intersects(e1: tuple[int, int, int, int], e2: tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = e1
        a1, b1, a2, b2 = e2
        return not (x2 < a1 or x1 > a2 or y2 < b1 or y1 > b2)

    def _should_merge(a: dict, b: dict) -> bool:
        ba = a["box"]
        bb = b["box"]
        area_a = _area(ba)
        area_b = _area(bb)
        if area_a <= 0 or area_b <= 0:
            return False

        # Avoid swallowing compact UI objects into long containers.
        aspect_a = _aspect(ba)
        aspect_b = _aspect(bb)
        ar_ratio = (max(aspect_a, aspect_b) / max(1e-6, min(aspect_a, aspect_b))) if min(aspect_a, aspect_b) > 0 else 999.0
        if ar_ratio > 5.0:
            return False

        # Require some relative area similarity (prevents tiny into giant).
        area_ratio = float(min(area_a, area_b) / float(max(area_a, area_b)))
        if area_ratio < 0.12:
            return False

        # Density similarity constraint (macro blocks should have comparable change density).
        da = float(a.get("density", 0.0))
        db = float(b.get("density", 0.0))
        if abs(da - db) > 0.22:
            return False

        return True

    # Smarter macro-only merge: proximity + heuristics (aspect/area/density).
    merged_macros: list[dict] = []
    for m in sorted(macros, key=lambda t: (t["box"][1], t["box"][0])):
        did_merge = False
        for i, cur in enumerate(merged_macros):
            small_a = (_area(m["box"]) < 12000)
            small_b = (_area(cur["box"]) < 12000)
            local_gap = 10 if (small_a and small_b) else int(max_gap)

            if not _intersects(_expanded(m["box"], local_gap), _expanded(cur["box"], local_gap)):
                continue
            if not _should_merge(m, cur):
                continue

            # merge boxes and accumulate change stats
            ax, ay, aw, ah = cur["box"]
            bx, by, bw, bh = m["box"]
            nx1 = min(ax, bx)
            ny1 = min(ay, by)
            nx2 = max(ax + aw, bx + bw)
            ny2 = max(ay + ah, by + bh)
            merged_box = (int(nx1), int(ny1), int(nx2 - nx1), int(ny2 - ny1))
            merged_macros[i] = {
                "box": merged_box,
                "kind": "macro",
                "changed_pixels": int(cur.get("changed_pixels", 0)) + int(m.get("changed_pixels", 0)),
                "density": float(max(float(cur.get("density", 0.0)), float(m.get("density", 0.0)))),
                "score": 0.0,
            }
            did_merge = True
            break
        if not did_merge:
            merged_macros.append(
                {
                    "box": tuple(m["box"]),
                    "kind": "macro",
                    "changed_pixels": int(m.get("changed_pixels", 0)),
                    "density": float(m.get("density", 0.0)),
                    "score": 0.0,
                }
            )

    # second pass to converge
    changed = True
    while changed:
        changed = False
        out: list[dict] = []
        for m in merged_macros:
            placed = False
            for i, cur in enumerate(out):
                small_a = (_area(m["box"]) < 12000)
                small_b = (_area(cur["box"]) < 12000)
                local_gap = 10 if (small_a and small_b) else int(max_gap)
                if not _intersects(_expanded(m["box"], local_gap), _expanded(cur["box"], local_gap)):
                    continue
                if not _should_merge(m, cur):
                    continue

                ax, ay, aw, ah = cur["box"]
                bx, by, bw, bh = m["box"]
                nx1 = min(ax, bx)
                ny1 = min(ay, by)
                nx2 = max(ax + aw, bx + bw)
                ny2 = max(ay + ah, by + bh)
                merged_box = (int(nx1), int(ny1), int(nx2 - nx1), int(ny2 - ny1))
                out[i] = {
                    "box": merged_box,
                    "kind": "macro",
                    "changed_pixels": int(cur.get("changed_pixels", 0)) + int(m.get("changed_pixels", 0)),
                    "density": float(max(float(cur.get("density", 0.0)), float(m.get("density", 0.0)))),
                    "score": 0.0,
                }
                placed = True
                changed = True
                break
            if not placed:
                out.append(m)
        merged_macros = out

    # Keep micros as-is (no merging).
    return merged_macros + micros


def find_changed_regions(
    *,
    original_bytes: bytes,
    altered_bytes: bytes,
    min_area: int = 900,
    min_dim: int = 18,
    max_regions: int = 12,
    merge_gap: int = 18,
    crop_pad: int = 10,
    include_primary_regions: bool = True,
    min_sub_area: int = 1500,
    debug_dir: str | None = None,
    # Mock-engine macro extractor params (SSIM+edge + morphology + clustering).
    use_mock_macro_extractor: bool = True,
    mock_diff_threshold: int = 40,
    mock_min_contour_area: int = 80,
    mock_morph_kernel_size: int = 25,
    mock_dbscan_eps: int = 120,
) -> tuple[np.ndarray, np.ndarray, list[DiffRegion]]:
    """
    Returns (original_bgr, altered_aligned_bgr, regions).
    Regions are bounding boxes of meaningful visual changes.
    """
    original_bgr = _decode_image(original_bytes)
    altered_bgr = _decode_image(altered_bytes)
    altered_bgr = _resize_to_match(original_bgr, altered_bgr)
    altered_aligned_bgr = align_images(original_bgr, altered_bgr)
    h_img, w_img = original_bgr.shape[:2]

    mask, part_masks = _compute_diff_mask_multi(original_bgr, altered_aligned_bgr)

    # MICRO lane from connected components on the main fused mask.
    # MACRO lane optionally uses the mock engine section extraction (contours + clustering)
    # to create cleaner grouped section boxes.
    num, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    micro_metas: list[dict] = []

    for i in range(1, num):
        x, y, w, h, _area = stats[i]
        if w < 10 or h < 10:
            continue

        bbox_area = int(w * h)
        roi = mask[y : y + h, x : x + w]
        changed = int(np.sum(roi > 0))
        density = (changed / bbox_area) if bbox_area > 0 else 0.0

        is_micro_region = (
            bbox_area < 2500
            and w >= 12
            and h >= 12
        )

        # Floating/corner UI preservation bias (chat widgets, fixed buttons, corner badges).
        if not is_micro_region:
            margin = 28
            near_edge = (
                x <= margin
                or y <= margin
                or (x + w) >= (w_img - margin)
                or (y + h) >= (h_img - margin)
            )
            if near_edge and bbox_area < 12000 and w >= 16 and h >= 16:
                aspect_ratio = w / float(h) if h > 0 else 0.0
                if 0.35 <= aspect_ratio <= 3.2:
                    gray_roi = cv2.cvtColor(
                        altered_aligned_bgr[y : y + h, x : x + w],
                        cv2.COLOR_BGR2GRAY,
                    )
                    edges = cv2.Canny(gray_roi, 70, 190)
                    edge_density = float(np.mean(edges > 0))
                    occupancy = float(np.mean(mask[y : y + h, x : x + w] > 0))
                    if edge_density >= 0.035 and occupancy >= 0.012 and changed >= 35:
                        is_micro_region = True

        if not is_micro_region:
            continue

        aspect_ratio = w / float(h) if h > 0 else 0.0
        if not (0.4 <= aspect_ratio <= 2.5):
            continue
        if changed < 25:
            continue
        occupancy = float(np.mean(mask[y : y + h, x : x + w] > 0))
        if occupancy < 0.015:
            continue

        gray_roi = cv2.cvtColor(
            altered_aligned_bgr[y : y + h, x : x + w],
            cv2.COLOR_BGR2GRAY,
        )
        edges = cv2.Canny(gray_roi, 80, 200)
        edge_density = float(np.mean(edges > 0))
        if edge_density < 0.04:
            continue

        micro_metas.append(
            {
                "box": (int(x), int(y), int(w), int(h)),
                "kind": "micro",
                "changed_pixels": int(changed),
                "density": float(density),
                "score": 0.0,
            }
        )

    macro_metas: list[dict] = []
    mock_thresh: np.ndarray | None = None
    if use_mock_macro_extractor:
        mock_thresh = _mask_mock_ssim_edge_threshold(
            original_bgr,
            altered_aligned_bgr,
            diff_threshold=mock_diff_threshold,
            morph_kernel_size=mock_morph_kernel_size,
        )
        mock_regions = _extract_mock_regions_from_mask(
            mock_thresh,
            min_contour_area=mock_min_contour_area,
        )
        merged_mock_regions = _merge_clustered_mock_regions(mock_regions, eps=mock_dbscan_eps)
        for r in merged_mock_regions:
            macro_metas.append(
                {
                    "box": (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])),
                    "kind": "macro",
                    "changed_pixels": int(r.get("changed_pixels", 0)),
                    "density": float(r.get("density", 0.0)),
                    "score": 0.0,
                }
            )
    else:
        # Fallback: previous macro extraction from connected components (existing behavior).
        for i in range(1, num):
            x, y, w, h, _area = stats[i]
            if w < 10 or h < 10:
                continue
            bbox_area = int(w * h)
            roi = mask[y : y + h, x : x + w]
            changed = int(np.sum(roi > 0))
            density = (changed / bbox_area) if bbox_area > 0 else 0.0
            aspect_ratio = (w / float(h)) if h > 0 else 0.0
            if aspect_ratio > 12 and h < 25:
                continue
            if bbox_area < min_area and density < 0.08:
                continue
            if density < 0.05:
                continue
            if w < min_dim and h < min_dim and bbox_area < (min_area * 2):
                continue
            macro_metas.append(
                {
                    "box": (int(x), int(y), int(w), int(h)),
                    "kind": "macro",
                    "changed_pixels": int(changed),
                    "density": float(density),
                    "score": 0.0,
                }
            )

    raw_box_metas: list[dict] = macro_metas + micro_metas

    merged_metas = _merge_box_metas(raw_box_metas, max_gap=merge_gap)

    def _box_changed_stats(box: tuple[int, int, int, int]) -> tuple[int, float]:
        x, y, w, h = box
        roi = mask[y : y + h, x : x + w]
        area = int(w * h)
        changed_px = int(np.sum(roi > 0))
        ratio = float(changed_px / area) if area > 0 else 0.0
        return changed_px, ratio

    def _containment_ratio(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
        ix, iy, iw, ih = inner
        ox, oy, ow, oh = outer
        ix1, iy1, ix2, iy2 = ix, iy, ix + iw, iy + ih
        ox1, oy1, ox2, oy2 = ox, oy, ox + ow, oy + oh
        inter_x1 = max(ix1, ox1)
        inter_y1 = max(iy1, oy1)
        inter_x2 = min(ix2, ox2)
        inter_y2 = min(iy2, oy2)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0
        inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
        inner_area = float(iw * ih) if (iw * ih) > 0 else 0.0
        return float(inter_area / inner_area) if inner_area > 0 else 0.0

    # Semantic containment suppression:
    # Suppress micro inside a dominant macro, but preserve isolated semantic micro changes.
    macro_metas = [mm for mm in merged_metas if mm.get("kind") == "macro"]
    micro_metas = [mm for mm in merged_metas if mm.get("kind") == "micro"]

    macro_stats: list[tuple[dict, int, float, int]] = []
    for mm in macro_metas:
        box = mm["box"]
        changed_px, changed_ratio = _box_changed_stats(box)
        macro_stats.append((mm, int(changed_px), float(changed_ratio), int(box[2] * box[3])))

    filtered_micros: list[dict] = []
    for mi in micro_metas:
        micro_box = mi["box"]
        micro_changed_px, _micro_changed_ratio = _box_changed_stats(micro_box)
        suppressed = False
        for (ma, macro_changed_px, macro_changed_ratio, macro_area) in macro_stats:
            macro_box = ma["box"]
            contained_ratio = _containment_ratio(micro_box, macro_box)
            if contained_ratio < 0.8:
                continue
            macro_dominates = (
                (macro_area > 12000)
                and (macro_changed_ratio > 0.10)
                and (macro_changed_px > (micro_changed_px * 12))
            )
            if macro_dominates:
                suppressed = True
                break
        if not suppressed:
            filtered_micros.append(mi)

    merged_metas = macro_metas + filtered_micros

    def box_score_meta(m: dict) -> float:
        x, y, w, h = m["box"]
        roi = mask[y : y + h, x : x + w]
        d = float(np.sum(roi > 0) / float(w * h)) if (w * h) > 0 else 0.0
        score = (w * h) * (1.0 + d)
        if (w * h) < 3000:
            score *= 1.8
        # MICRO should win ranking when isolated and meaningful.
        if m.get("kind") == "micro":
            score *= 4.0
        return float(score)

    for m in merged_metas:
        m["score"] = box_score_meta(m)

    # Final output priority:
    # 1) dominant/meaningful macro regions (readability over granularity)
    # 2) isolated meaningful micro regions
    macros_sorted = sorted(
        [mm for mm in merged_metas if mm.get("kind") == "macro"],
        key=lambda mm: float(mm.get("score", 0.0)),
        reverse=True,
    )
    micros_sorted = sorted(
        [mm for mm in merged_metas if mm.get("kind") == "micro"],
        key=lambda mm: float(mm.get("score", 0.0)),
        reverse=True,
    )

    merged_metas = (macros_sorted + micros_sorted)[:max_regions]

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "mask_fused.png"), mask)
        if use_mock_macro_extractor and mock_thresh is not None:
            cv2.imwrite(os.path.join(debug_dir, "mask_mock.png"), mock_thresh)
        for name, pm in part_masks.items():
            cv2.imwrite(os.path.join(debug_dir, f"mask_{name}.png"), pm)
        # overlay components
        overlay = altered_aligned_bgr.copy()
        for m in merged_metas:
            (x, y, w, h) = m["box"]
            color = (0, 255, 0) if (w * h) < 2500 else (0, 0, 255)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        cv2.imwrite(os.path.join(debug_dir, "components_overlay.png"), overlay)

    regions: list[DiffRegion] = []
    region_idx = 1
    for primary_idx, m in enumerate(merged_metas, start=1):
        (x, y, w, h) = m["box"]
        x0 = max(0, x - crop_pad)
        y0 = max(0, y - crop_pad)
        x1 = min(w_img, x + w + crop_pad)
        y1 = min(h_img, y + h + crop_pad)
        if x1 <= x0 or y1 <= y0:
            continue
        orig_crop_primary = original_bgr[y0:y1, x0:x1].copy()
        alt_crop_primary = altered_aligned_bgr[y0:y1, x0:x1].copy()
        mask_crop_primary = mask[y0:y1, x0:x1]
        area_primary = int((x1 - x0) * (y1 - y0))
        changed_primary = int(np.sum(mask_crop_primary > 0))
        changed_ratio_primary = float(changed_primary / area_primary) if area_primary > 0 else 0.0

        # Dominant Region Suppression:
        # If this primary region is clearly the "main" changed UI block, don't emit
        # its sub-regions. This prevents noisy, fragmented children from flooding
        # output/UI while keeping recall via the parent crop.
        is_dominant = (changed_ratio_primary > 0.12) and (area_primary > 8000)

        # Find sub regions inside this primary crop.
        sub_boxes = _find_sub_regions(orig_crop_primary, alt_crop_primary, min_sub_area=min_sub_area)

        if include_primary_regions:
            regions.append(
                DiffRegion(
                    idx=region_idx,
                    level="primary",
                    kind=str(m.get("kind") or "macro"),
                    parent_idx=None,
                    x=x0,
                    y=y0,
                    w=x1 - x0,
                    h=y1 - y0,
                    area=area_primary,
                    changed_pixels=changed_primary,
                    changed_ratio=changed_ratio_primary,
                    original_crop_bgr=orig_crop_primary,
                    altered_crop_bgr=alt_crop_primary,
                )
            )
            parent_ref = region_idx
            region_idx += 1
        else:
            parent_ref = None

        # If sub regions exist, return them too (more precise OCR targets),
        # but suppress them when the parent is dominant.
        if (not is_dominant) and RETURN_SUB_REGIONS:
            for (sx, sy, sw, sh) in sub_boxes:
                lx0 = max(0, sx)
                ly0 = max(0, sy)
                lx1 = min(orig_crop_primary.shape[1], sx + sw)
                ly1 = min(orig_crop_primary.shape[0], sy + sh)
                if lx1 <= lx0 or ly1 <= ly0:
                    continue

                sub_orig = orig_crop_primary[ly0:ly1, lx0:lx1].copy()
                sub_alt = alt_crop_primary[ly0:ly1, lx0:lx1].copy()
                if _is_low_information(sub_orig) and _is_low_information(sub_alt):
                    continue

                gx0 = x0 + lx0
                gy0 = y0 + ly0
                gw = lx1 - lx0
                gh = ly1 - ly0
                mask_sub = mask[gy0 : gy0 + gh, gx0 : gx0 + gw]
                area_sub = int(gw * gh)
                changed_sub = int(np.sum(mask_sub > 0))
                changed_ratio_sub = float(changed_sub / area_sub) if area_sub > 0 else 0.0

                regions.append(
                    DiffRegion(
                        idx=region_idx,
                        level="sub",
                        kind=str(m.get("kind") or "macro"),
                        parent_idx=parent_ref,
                        x=gx0,
                        y=gy0,
                        w=gw,
                        h=gh,
                        area=area_sub,
                        changed_pixels=changed_sub,
                        changed_ratio=changed_ratio_sub,
                        original_crop_bgr=sub_orig,
                        altered_crop_bgr=sub_alt,
                    )
                )
                region_idx += 1

    def suppress_contained_regions(rs: list[DiffRegion]) -> list[DiffRegion]:
        """
        Suppress redundant contained regions using semantic rules:
        - Never suppress micro regions here (micro suppression handled earlier via dominant-macro logic).
        - Suppress macro regions contained within much larger macro regions (dedupe).
        """
        out: list[DiffRegion] = []
        for r in rs:
            if getattr(r, "kind", "macro") == "micro":
                out.append(r)
                continue

            is_contained = False
            for other in rs:
                if r.idx == other.idx:
                    continue
                if getattr(other, "kind", "macro") != "macro":
                    continue
                if (
                    r.x >= other.x
                    and r.y >= other.y
                    and (r.x + r.w) <= (other.x + other.w)
                    and (r.y + r.h) <= (other.y + other.h)
                ):
                    if other.area > (r.area * 2):
                        is_contained = True
                        break
            if not is_contained:
                out.append(r)
        return out

    regions = suppress_contained_regions(regions)

    return original_bgr, altered_aligned_bgr, regions


def save_region_pairs(regions: list[DiffRegion], out_dir: str) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for r in regions:
        old_path = os.path.join(out_dir, f"region_{r.idx}_old.png")
        new_path = os.path.join(out_dir, f"region_{r.idx}_new.png")
        cv2.imwrite(old_path, r.original_crop_bgr)
        cv2.imwrite(new_path, r.altered_crop_bgr)
        outputs.append({"idx": r.idx, "old_path": old_path, "new_path": new_path, "box": [r.x, r.y, r.w, r.h]})
    return outputs
