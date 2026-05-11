import cv2
import numpy as np
from typing import Optional, Tuple


def detect_terminal(
    img: np.ndarray,
    threshold_block_size: int = 11,
    threshold_c: int = 3,
    min_area_pct: float = 0.8,
    morph_kernel: int = 5,
    blur_kernel: int = 5,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """
    Locate the dominant wire terminal object in the image.

    Parameters
    ----------
    threshold_block_size : odd int — adaptive threshold neighbourhood size
    threshold_c          : int    — constant subtracted from the mean
    min_area_pct         : float  — minimum contour area as % of image area
    morph_kernel         : odd int — morphological close/open kernel size
    blur_kernel          : odd int — Gaussian pre-blur kernel size

    Returns
    -------
    (contour, (x, y, w, h)) or (None, None) if nothing found.
    """
    if img is None or img.size == 0:
        return None, None

    # Ensure odd values (safety guard)
    if threshold_block_size % 2 == 0:
        threshold_block_size += 1
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    if morph_kernel % 2 == 0:
        morph_kernel += 1

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=threshold_block_size,
        C=threshold_c,
    )

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, morph_kernel - 2), max(3, morph_kernel - 2)))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN,  kernel_open,  iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    img_area  = img.shape[0] * img.shape[1]
    min_area  = img_area * (min_area_pct / 100.0)
    max_area  = img_area * 0.98

    valid = [c for c in contours if min_area < cv2.contourArea(c) < max_area]
    if not valid:
        return None, None

    largest = max(valid, key=cv2.contourArea)
    bbox = cv2.boundingRect(largest)
    return largest, bbox


def _gradient_map(gray: np.ndarray) -> np.ndarray:
    """Normalised Sobel gradient magnitude (uint8).

    Using gradient magnitude instead of raw intensity makes template matching
    invariant to global brightness and moderate contrast shifts.
    """
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    cv2.normalize(mag, mag, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


def match_template_rotated(
    img_gray: np.ndarray,
    template_gray: np.ndarray,
    angle_range: int = 20,
    angle_step: int = 2,
) -> Tuple[Optional[Tuple[float, float]], float, float]:
    """
    Gradient-based, coarse-to-fine rotation template matching with
    sub-pixel peak refinement.

    Improvements over raw-pixel matching:
    - Sobel gradient magnitude preprocessing: invariant to global
      brightness / exposure changes.
    - Two-stage angle search: coarse sweep at `angle_step`, then 1-degree
      refinement around the best coarse angle.  Better angular accuracy
      with minimal extra computation.
    - Sub-pixel peak localisation via parabolic interpolation on the
      correlation response map.  Reduces position error to <0.5 px.

    Parameters
    ----------
    img_gray      : grayscale scene image
    template_gray : grayscale template (cropped from Learn image)
    angle_range   : search ± this many degrees
    angle_step    : coarse increment between tested angles (degrees)

    Returns
    -------
    (top_left, angle_deg, confidence)
        top_left   – (x, y) float sub-pixel top-left in img, or None
        angle_deg  – CCW rotation applied to template for best match
        confidence – normalised match score [0..1]
    """
    if img_gray is None or template_gray is None:
        return None, 0.0, 0.0

    th, tw = template_gray.shape[:2]
    ih, iw = img_gray.shape[:2]
    if tw >= iw or th >= ih:
        return None, 0.0, 0.0

    # Gradient magnitude features (lighting-invariant)
    tmpl_feat  = _gradient_map(template_gray)
    scene_feat = _gradient_map(img_gray)

    center = (tw // 2, th // 2)
    coarse_step = max(2, angle_step)
    coarse_angles = list(range(-angle_range, angle_range + 1, coarse_step))

    best_val: float = -np.inf
    best_loc: Optional[Tuple[int, int]] = None
    best_angle: float = 0.0

    # ── Stage 1: coarse angle sweep ──
    for angle in coarse_angles:
        M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(
            tmpl_feat, M, (tw, th), borderMode=cv2.BORDER_CONSTANT)
        result = cv2.matchTemplate(scene_feat, rotated, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_val:
            best_val = max_val
            best_loc = max_loc
            best_angle = float(angle)

    # ── Stage 2: fine 1° refinement around best coarse angle ──
    for angle in range(int(best_angle) - coarse_step,
                       int(best_angle) + coarse_step + 1):
        if float(angle) in coarse_angles:
            continue
        M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(
            tmpl_feat, M, (tw, th), borderMode=cv2.BORDER_CONSTANT)
        result = cv2.matchTemplate(scene_feat, rotated, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_val:
            best_val = max_val
            best_loc = max_loc
            best_angle = float(angle)

    if best_loc is None:
        return None, 0.0, 0.0

    # ── Stage 3: sub-pixel peak refinement (parabolic interpolation) ──
    M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rotated = cv2.warpAffine(
        tmpl_feat, M, (tw, th), borderMode=cv2.BORDER_CONSTANT)
    result = cv2.matchTemplate(scene_feat, rotated, cv2.TM_CCOEFF_NORMED)
    px, py = best_loc
    rh_r, rw_r = result.shape
    sub_x, sub_y = float(px), float(py)
    if 0 < px < rw_r - 1:
        denom = (2.0 * result[py, px]
                 - result[py, px - 1] - result[py, px + 1])
        if abs(denom) > 1e-6:
            sub_x = px + 0.5 * (result[py, px - 1] - result[py, px + 1]) / denom
    if 0 < py < rh_r - 1:
        denom = (2.0 * result[py, px]
                 - result[py - 1, px] - result[py + 1, px])
        if abs(denom) > 1e-6:
            sub_y = py + 0.5 * (result[py - 1, px] - result[py + 1, px]) / denom

    return (sub_x, sub_y), best_angle, float(best_val)
