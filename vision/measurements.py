import cv2
import numpy as np
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────────
# Crimp height
# ─────────────────────────────────────────────────────────────────────

def measure_crimp_height(roi: np.ndarray) -> float:
    """
    Estimate the crimp-barrel height in the given ROI.

    Approach: find the vertical span of the main edge structure.
    Uses Canny edges → row-wise projection → first/last active row.

    Returns height in pixels (fallback: full ROI height).
    """
    if roi is None or roi.size == 0:
        return 0.0
    h, w = roi.shape[:2]
    if h < 4 or w < 4:
        return float(h)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 30, 90)

    # Row projection: which rows have significant horizontal edges
    row_sums = edges.sum(axis=1).astype(np.float32)
    threshold = max(1.0, row_sums.max() * 0.08)
    active_rows = np.where(row_sums >= threshold)[0]

    if len(active_rows) < 2:
        return float(h)
    return float(active_rows[-1] - active_rows[0])


# ─────────────────────────────────────────────────────────────────────
# Strip length (exposed conductor)
# ─────────────────────────────────────────────────────────────────────

def measure_strip_length(roi: np.ndarray) -> float:
    """
    Estimate the length of the stripped (bare) conductor region.

    Approach: the bare conductor has low HSV saturation and medium-high
    value. Sum the bare-metal mask column-wise and measure horizontal span.

    Returns length in pixels (0 if indeterminate).
    """
    if roi is None or roi.size == 0:
        return 0.0
    h, w = roi.shape[:2]
    if h < 4 or w < 4:
        return 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Bare conductor: low saturation, medium-high value
    bare_mask = cv2.inRange(hsv, (0, 0, 70), (180, 65, 255))

    col_sums = bare_mask.sum(axis=0)
    # Column must have enough "bare" pixels to count (15% of height)
    active_cols = np.where(col_sums >= h * 0.15 * 255)[0]

    if len(active_cols) < 2:
        return 0.0
    return float(active_cols[-1] - active_cols[0])


# ─────────────────────────────────────────────────────────────────────
# Strand count
# ─────────────────────────────────────────────────────────────────────

def count_strands(roi: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
    """
    Count individual conductor strands in the ROI.

    Approach:
      1. CLAHE contrast enhancement.
      2. Otsu threshold.
      3. Erosion to separate touching strands.
      4. Connected components — filter by area to keep strand-sized blobs.

    Returns (count, colour_viz) where colour_viz is a BGR image
    highlighting each detected strand blob.
    """
    if roi is None or roi.size == 0:
        return 0, None
    h, w = roi.shape[:2]
    if h < 6 or w < 6:
        return 0, None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # CLAHE for local contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Separate touching strands
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(thresh, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(eroded)

    roi_area = h * w
    min_area = max(4, roi_area * 0.002)   # at least 0.2 % of ROI
    max_area = roi_area * 0.35            # no single blob > 35 %

    STRAND_COLORS = [
        (0, 255, 255),
        (255, 100, 255),
        (100, 255, 100),
        (255, 200, 50),
        (50, 200, 255),
        (255, 80, 80),
    ]

    viz = np.zeros_like(roi)
    count = 0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            color = STRAND_COLORS[count % len(STRAND_COLORS)]
            viz[labels == i] = color
            count += 1

    return count, viz
