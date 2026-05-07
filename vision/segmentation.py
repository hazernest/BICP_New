import cv2
import numpy as np
from typing import Tuple


def segment_parts(
    img: np.ndarray,
    metal_max_sat: int = 60,
    metal_min_val: int = 60,
    ins_min_sat: int = 55,
    ins_min_val: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment a wire terminal image into metal and insulation masks.

    Parameters
    ----------
    metal_max_sat : upper HSV-S bound for metal region (low saturation = grey/silver)
    metal_min_val : lower HSV-V bound for metal region (exclude very dark pixels)
    ins_min_sat   : lower HSV-S bound for insulation (coloured rubber/plastic)
    ins_min_val   : lower HSV-V bound for insulation (exclude near-black)

    Returns
    -------
    metal_mask, insulation_mask  — both uint8, values 0 or 255.
    """
    if img is None or img.size == 0:
        empty = np.zeros(img.shape[:2], dtype=np.uint8) if img is not None else np.zeros((1, 1), dtype=np.uint8)
        return empty, empty

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    metal_mask = cv2.inRange(hsv, (0, 0, metal_min_val), (180, metal_max_sat, 255))
    insulation_mask = cv2.inRange(hsv, (0, ins_min_sat, ins_min_val), (180, 255, 255))

    # Prefer insulation label on overlap
    metal_mask = cv2.bitwise_and(metal_mask, cv2.bitwise_not(insulation_mask))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    metal_mask = cv2.morphologyEx(metal_mask, cv2.MORPH_CLOSE, kernel)
    insulation_mask = cv2.morphologyEx(insulation_mask, cv2.MORPH_CLOSE, kernel)

    return metal_mask, insulation_mask
