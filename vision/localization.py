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
