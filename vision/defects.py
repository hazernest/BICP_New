import cv2
import numpy as np
from typing import Optional


# ─────────────────────────────────────────────────────────────────────
# Surface contamination
# ─────────────────────────────────────────────────────────────────────

def detect_contamination(roi: np.ndarray, dark_thresh: int = 45, texture_pct: int = 87, min_px: int = 60) -> Optional[np.ndarray]:
    """
    Detect surface contamination (oil, dust, dark foreign material) on metal.

    Approach:
      - Mask for the metal region (low HSV saturation).
      - Within metal: flag very dark pixels (possible dirt/grease).
      - Also flag regions with abnormally high local texture variance
        (unusual surface texture compared to smooth metal).

    Returns a binary mask (uint8, 255 = contaminated) or None if nothing found.
    """
    if roi is None or roi.size == 0:
        return None
    h, w = roi.shape[:2]
    if h < 10 or w < 10:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Metal surface pixels
    metal_mask = cv2.inRange(hsv, (0, 0, 60), (180, 60, 255))

    # Dark contamination on metal
    dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, dark_thresh))
    dark_on_metal = cv2.bitwise_and(dark_mask, metal_mask)

    # Texture variance (high = unusual texture)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    mean_f = cv2.blur(gray_f, (9, 9))
    sq_mean = cv2.blur(gray_f ** 2, (9, 9))
    variance = sq_mean - mean_f ** 2
    variance = np.clip(variance, 0, None)

    if variance.max() > 0:
        var_thresh = float(np.percentile(variance, texture_pct))
        high_var = (variance > var_thresh).astype(np.uint8) * 255
        high_var_on_metal = cv2.bitwise_and(high_var, metal_mask)
    else:
        high_var_on_metal = np.zeros((h, w), dtype=np.uint8)

    combined = cv2.bitwise_or(dark_on_metal, high_var_on_metal)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # Only report if at least min_px flagged pixels
    if int(combined.sum()) < min_px * 255:
        return None
    return combined


# ─────────────────────────────────────────────────────────────────────
# Corrosion / oxidation
# ─────────────────────────────────────────────────────────────────────

def detect_corrosion(roi: np.ndarray, min_px: int = 120, hue_expand: int = 0) -> Optional[np.ndarray]:
    """
    Detect corrosion and oxidation by HSV colour ranges.

    Targets:
      - Rust (iron oxide): orange-red hue, moderate saturation.
      - Copper green (verdigris): yellow-green hue, moderate saturation.
      - Brown tarnish: low hue, moderate saturation, low-medium value.

    Returns binary mask (uint8, 255 = corrosion) or None.
    """
    if roi is None or roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Rust / orange-brown: H 0–22 (hue_expand widens range)
    rust1 = cv2.inRange(hsv, (0, 50, 30), (min(180, 22 + hue_expand), 255, 210))
    # Rust wrap-around: H 155–180
    rust2 = cv2.inRange(hsv, (max(0, 155 - hue_expand), 50, 30), (180, 255, 210))
    rust = cv2.bitwise_or(rust1, rust2)

    # Verdigris / green oxidation: H 35–90
    green_ox = cv2.inRange(hsv, (35, 40, 20), (90, 255, 180))

    # Brown tarnish: H 10–30, medium S, low-medium V
    brown = cv2.inRange(hsv, (10, 30, 20), (30, 200, 130))

    combined = cv2.bitwise_or(cv2.bitwise_or(rust, green_ox), brown)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    if int(combined.sum()) < min_px * 255:
        return None
    return combined


# ─────────────────────────────────────────────────────────────────────
# Scratch detection
# ─────────────────────────────────────────────────────────────────────

def detect_scratches(roi: np.ndarray, min_aspect: float = 3.5, min_area: int = 30) -> Optional[np.ndarray]:
    """
    Detect scratches using directional gradient analysis.

    Scratches appear as elongated high-gradient features on an otherwise
    smooth metallic surface. After thresholding the gradient magnitude,
    connected components with high aspect ratio (major/minor > 3) are
    classified as scratches.

    Returns binary mask (uint8, 255 = scratch) or None.
    """
    if roi is None or roi.size == 0:
        return None
    h, w = roi.shape[:2]
    if h < 10 or w < 10:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Gradient magnitude
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edge_thresh = cv2.threshold(
        mag_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(edge_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scratch_mask = np.zeros((h, w), dtype=np.uint8)

    for c in contours:
        if cv2.contourArea(c) < 15:
            continue
        if len(c) < 5:
            continue
        try:
            _, (minor, major), _ = cv2.fitEllipse(c)
        except cv2.error:
            continue
        if major > 0 and minor > 0 and (major / (minor + 1e-6)) > min_aspect:
            cv2.drawContours(scratch_mask, [c], -1, 255, -1)

    if int(scratch_mask.sum()) < min_area * 255:
        return None
    return scratch_mask
