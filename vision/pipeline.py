import cv2
import math
import numpy as np
from typing import Optional, Tuple, List

from vision.localization import detect_terminal, match_template_rotated
from vision.segmentation import segment_parts
from vision.measurements import measure_crimp_height, measure_strip_length, count_strands
from vision.defects import detect_contamination, detect_corrosion, detect_scratches


# Overlay colour palette (BGR)
_COL_METAL = (160, 110, 40)
_COL_INSULATION = (40, 180, 60)
_COL_TERMINAL = (80, 255, 120)
_COL_CONTAMINATION = (0, 0, 220)
_COL_CORROSION = (0, 100, 255)
_COL_SCRATCH = (220, 0, 200)
_COL_PASS = (60, 210, 60)
_COL_FAIL = (40, 40, 220)
_FONT = cv2.FONT_HERSHEY_SIMPLEX

_LEGEND = [
    ("Metal",         _COL_METAL),
    ("Insulation",    _COL_INSULATION),
    ("Contamination", _COL_CONTAMINATION),
    ("Corrosion",     _COL_CORROSION),
    ("Scratch",       _COL_SCRATCH),
]

# Default pipeline parameters (match LearnTab slider defaults)
_DEFAULT_PARAMS = {
    "threshold_block_size": 11,
    "threshold_c":          3,
    "min_area_pct":         0.8,
    "morph_kernel":         5,
    "metal_max_sat":        60,
    "metal_min_val":        60,
    "ins_min_sat":          55,
    "ins_min_val":          30,
    "blur_kernel":          5,
}

# Default defect parameters (match RoiTab slider defaults)
_DEFAULT_DEFECT_PARAMS = {
    # ROI 1 — defect detection
    "dark_thresh":      45,
    "texture_pct":      87,
    "contam_min_px":    60,
    "corr_min_px":      120,
    "hue_expand":       0,
    "min_aspect":       3.5,
    "scratch_min_area": 30,
    # ROI 2 — wire presence
    "wire_thresh":      80,
    "min_coverage_pct": 10,
}


def _put(img, text, xy, color, scale=0.38, thickness=1):
    cv2.putText(img, text, xy, _FONT, scale, color, thickness, cv2.LINE_AA)


def draw_anomaly_regions(
    roi_view: np.ndarray,
    amap: np.ndarray,
    viz_style: str,
    color: tuple = (0, 0, 255),
    min_area: int = 40,
    amap_thresh: int = 180,
) -> None:
    """Draw anomaly region markers on *roi_view* (in-place) based on *viz_style*.

    Parameters
    ----------
    roi_view    : BGR crop (slice of the overlay) — modified in-place.
    amap        : uint8 anomaly map, same H×W as roi_view.
    viz_style   : one of 'heatmap', 'heatmap+contour', 'heatmap+ellipse',
                  'heatmap+bbox', 'contour'.
    color       : BGR colour for drawn shapes.
    min_area    : minimum contour area (pixels) to draw.
    amap_thresh : amap pixel value [0-255] above which a pixel is considered anomalous.
    """
    if viz_style == "heatmap":
        return  # nothing extra to draw

    # Resize amap to match roi_view exactly (may differ due to feature-map upsampling)
    h, w = roi_view.shape[:2]
    amap_rs = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

    _, mask = cv2.threshold(amap_rs, amap_thresh, 255, cv2.THRESH_BINARY)
    # Morphological close to merge nearby patches
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if viz_style == "contour":
        # Clear heatmap from roi_view before drawing — caller did not blend heatmap
        pass  # heatmap blending is skipped in the caller for this style

    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        if viz_style in ("heatmap+contour", "contour"):
            cv2.drawContours(roi_view, [cnt], -1, color, 2)
        elif viz_style == "heatmap+ellipse":
            if len(cnt) >= 5:
                ellipse = cv2.fitEllipse(cnt)
                cv2.ellipse(roi_view, ellipse, color, 2)
            else:
                cv2.drawContours(roi_view, [cnt], -1, color, 2)
        elif viz_style == "heatmap+bbox":
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            cv2.rectangle(roi_view, (rx, ry), (rx + rw, ry + rh), color, 2)


def _blend_mask(overlay, mask, color_bgr, alpha=0.45):
    tint = np.zeros_like(overlay)
    tint[mask > 0] = color_bgr
    cv2.addWeighted(tint, alpha, overlay, 1 - alpha, 0, dst=overlay)


def _draw_legend(img):
    x0, y0 = 6, 6
    row_h = 14
    box_w, box_h = 10, 8
    pad = 4
    panel_w = 115
    panel_h = len(_LEGEND) * row_h + pad * 2

    cv2.rectangle(img, (x0 - 2, y0 - 2),
                  (x0 + panel_w, y0 + panel_h), (20, 20, 30), -1)

    for i, (label, color) in enumerate(_LEGEND):
        y = y0 + pad + i * row_h
        cv2.rectangle(img, (x0 + pad, y), (x0 + pad + box_w, y + box_h), color, -1)
        _put(img, label, (x0 + pad + box_w + 4, y + box_h),
             (180, 180, 180), scale=0.34)


def _contour_angle_deg(contour: np.ndarray) -> float:
    """Orientation angle of a contour in degrees, using image moments.

    Returns a value in the range (-90, 90).  Unlike cv2.minAreaRect there
    is no 90-degree flip ambiguity — the value is deterministic and
    continuous for the same contour shape, so delta-angle on the same
    image is always 0.
    """
    M = cv2.moments(contour)
    denom = M['mu20'] - M['mu02']
    if abs(denom) < 1e-6 and abs(M['mu11']) < 1e-6:
        return 0.0  # near-circular — no dominant axis
    theta = 0.5 * math.atan2(2.0 * M['mu11'], denom)
    return math.degrees(theta)


class VisionPipeline:
    """
    Classical CV pipeline for wire terminal inspection (CPU-only).
    Stores the last-used Learn parameters so Inspect re-uses them.
    """

    def __init__(self):
        self._params: dict = dict(_DEFAULT_PARAMS)
        self._terminal_bbox = None                              # set by learn()
        self._roi_defect_params: list = [
            dict(_DEFAULT_DEFECT_PARAMS),
            dict(_DEFAULT_DEFECT_PARAMS),
        ]
        # Pixel offsets from terminal centre: (rel_cx, rel_cy, w_px, h_px)
        # Set when user draws an ROI after running Learn; persists across Reset.
        self._roi_relative: list = [None, None]
        # Template captured during Learn for rotation-aware matching
        self._template_gray: Optional[np.ndarray] = None
        self._learned_contour: Optional[np.ndarray] = None
        self._template_pad: int = 0
        # Offset (in px) from template top-left to the terminal centre captured at Learn.
        # Accounts for edge-clamping that makes the centre != (tt_w/2, tt_h/2).
        self._template_center_offset: tuple = (0.0, 0.0)
        # Original terminal bbox size at Learn time (w, h) in pixels.
        self._template_bbox_size: tuple = (0, 0)
        # Reference centre (first successful Learn) — never overwritten
        self._ref_cx: Optional[float] = None
        self._ref_cy: Optional[float] = None
        self._ref_angle: float = 0.0          # minAreaRect angle of the reference contour
        # Last detected transform relative to reference
        self._last_dx: float = 0.0
        self._last_dy: float = 0.0
        self._last_angle: float = 0.0
        # Per-ROI no-wire reference templates and measurement baselines
        self._roi_no_wire_template: list = [None, None]  # grayscale crops from no-wire learn
        self._roi_baseline_h: list = [None, None]        # normalized y [0,1] within ROI crop
        self._roi_baseline_v: list = [None, None]        # normalized x [0,1] within ROI crop
        self._roi_baseline_h_dir: list = ['up', 'up']    # 'up' or 'down'
        self._roi_baseline_v_dir: list = ['left', 'left'] # 'left' or 'right'
        # Filled contour mask from no-wire template (uint8, same size as template)
        self._roi_edge_mask: list = [None, None]
        # Filled hole mask — interior voids in the template shape (uint8)
        self._roi_hole_mask: list = [None, None]
        # BGR edge-overlay preview image stored after learn_roi_no_wire
        self._roi_edge_preview: list = [None, None]

    @property
    def terminal_bbox(self):
        return self._terminal_bbox

    @property
    def ref_centre(self) -> Optional[Tuple[float, float]]:
        """Centre of the terminal as captured on the first Learn, or None."""
        if self._ref_cx is None:
            return None
        return (self._ref_cx, self._ref_cy)

    @property
    def last_transform(self) -> Tuple[float, float, float]:
        """(dx_px, dy_px, angle_deg) relative to the first-Learn reference."""
        return (self._last_dx, self._last_dy, self._last_angle)

    def set_roi_defect_params(self, roi_index: int, params: dict):
        """Called by RoiTab whenever a defect slider changes."""
        self._roi_defect_params[roi_index].update(params)

    def set_roi_relative(self, roi_index: int, rel_def):
        """
        Store ROI as fractional offsets from the terminal bbox so it can
        be re-projected even after the display is reset.
        rel_def = (dx_frac, dy_frac, w_frac, h_frac)  or None to clear.
        """
        self._roi_relative[roi_index] = rel_def

    @property
    def has_roi_defined(self) -> bool:
        """True if at least one relative ROI has been locked in."""
        return any(r is not None for r in self._roi_relative)

    @property
    def roi_no_wire_learned(self) -> list:
        """Boolean list [roi0_learned, roi1_learned]."""
        return [t is not None for t in self._roi_no_wire_template]

    def reset_reference(self):
        """Clear the saved template and reference so the next Learn starts fresh.
        ROI relative definitions are kept so the user doesn't have to redraw them."""
        self._ref_cx = None
        self._ref_cy = None
        self._ref_angle = 0.0
        self._last_dx = 0.0
        self._last_dy = 0.0
        self._last_angle = 0.0
        self._template_gray = None
        self._learned_contour = None
        self._template_pad = 0
        self._template_center_offset = (0.0, 0.0)
        self._template_bbox_size = (0, 0)
        self._terminal_bbox = None
        self._roi_no_wire_template = [None, None]
        self._roi_baseline_h = [None, None]
        self._roi_baseline_v = [None, None]
        self._roi_baseline_h_dir = ['up', 'up']
        self._roi_baseline_v_dir = ['left', 'left']
        self._roi_edge_mask = [None, None]
        self._roi_edge_preview = [None, None]
        self._roi_hole_mask = [None, None]

    def learn_roi_no_wire(self, img: np.ndarray, roi_index: int,
                          lower_bound: int = 0, upper_bound: int = 255) -> str:
        """Capture a no-wire reference crop and build an edge mask from histogram bounds.

        Pixels in [lower_bound, upper_bound] form the terminal mask.  The mask
        outline is used during inspection to exclude the bare-terminal area from
        wire detection.
        """
        if img is None or img.size == 0:
            return "No image loaded."
        rel = self._roi_relative[roi_index]
        if rel is None:
            return "Draw ROI first."
        if self._terminal_bbox is None:
            return "Run Learn (main) first to detect terminal."
        bx, by, bw, bh = self._terminal_bbox
        term_cx = bx + bw / 2.0
        term_cy = by + bh / 2.0
        rel_cx_px, rel_cy_px, w_px, h_px = rel
        cx = term_cx + rel_cx_px
        cy = term_cy + rel_cy_px
        roi_crop = _extract_rotated_roi(img, cx, cy, int(w_px), int(h_px), 0.0)
        if roi_crop is None or roi_crop.size == 0:
            return "ROI is out of image bounds."
        gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY) if roi_crop.ndim == 3 else roi_crop
        self._roi_no_wire_template[roi_index] = gray.copy()
        self._build_edge_mask(roi_index, gray, lower_bound, upper_bound)
        return f"ROI {roi_index + 1}: no-wire template saved ({int(w_px)}\u00d7{int(h_px)} px)."

    def update_roi_edge_mask(self, roi_index: int, lower_bound: int, upper_bound: int):
        """Recompute the edge mask from the stored no-wire template with new bounds.

        Call this when the histogram sliders change after Learn (No Wire).
        """
        gray = self._roi_no_wire_template[roi_index]
        if gray is None:
            return
        self._build_edge_mask(roi_index, gray, lower_bound, upper_bound)

    def _build_edge_mask(self, roi_index: int, gray: np.ndarray,
                         lower_bound: int, upper_bound: int):
        """Compute and store the histogram-range mask, hole mask, and BGR preview."""
        mask = np.where(
            (gray >= lower_bound) & (gray <= upper_bound),
            np.uint8(255), np.uint8(0)
        )
        self._roi_edge_mask[roi_index] = mask

        # Use RETR_CCOMP to separate outer contours from inner holes
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        outer_cnts, hole_cnts = [], []
        if hier is not None:
            for i, cnt in enumerate(cnts):
                if hier[0][i][3] < 0:   # no parent → outer boundary
                    outer_cnts.append(cnt)
                else:                   # has parent → interior hole
                    hole_cnts.append(cnt)

        # Store filled hole mask (for potential inspection use)
        hole_mask = np.zeros(gray.shape, dtype=np.uint8)
        if hole_cnts:
            cv2.drawContours(hole_mask, hole_cnts, -1, 255, thickness=cv2.FILLED)
        self._roi_hole_mask[roi_index] = hole_mask

        # Build BGR preview: green tint + green outer outline + red hole outline
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        tint = np.zeros_like(preview)
        tint[mask > 0] = (60, 200, 80)
        cv2.addWeighted(tint, 0.45, preview, 0.55, 0, dst=preview)
        cv2.drawContours(preview, outer_cnts, -1, (0, 255, 80), 1)   # bright green
        cv2.drawContours(preview, hole_cnts,  -1, (0, 0, 255), 1)    # red
        self._roi_edge_preview[roi_index] = preview

    def set_roi_baseline(self, roi_index: int, axis: str, frac: float):
        """Store a normalized baseline position for a ROI.

        axis : 'h' → horizontal baseline (normalized y within ROI [0,1])
               'v' → vertical baseline   (normalized x within ROI [0,1])
        frac : position in [0, 1]
        """
        if axis == 'h':
            self._roi_baseline_h[roi_index] = max(0.0, min(1.0, frac))
        elif axis == 'v':
            self._roi_baseline_v[roi_index] = max(0.0, min(1.0, frac))

    def set_roi_baseline_dir(self, roi_index: int, axis: str, direction: str):
        """Set the measurement direction for an H or V baseline.

        axis='h'  direction: 'up'   → measure wire rows above the baseline
                             'down' → measure wire rows below the baseline
        axis='v'  direction: 'left'  → measure wire cols to the left of the baseline
                             'right' → measure wire cols to the right of the baseline
        """
        if axis == 'h' and direction in ('up', 'down'):
            self._roi_baseline_h_dir[roi_index] = direction
        elif axis == 'v' and direction in ('left', 'right'):
            self._roi_baseline_v_dir[roi_index] = direction

    # ──────────────────────────────────────────────────────────────────
    # Learn mode
    # ──────────────────────────────────────────────────────────────────

    def learn(self, img: np.ndarray, params: dict = None) -> Optional[np.ndarray]:
        """
        Detect the terminal outline and capture a template for rotation-aware matching.

        Parameters
        ----------
        params : dict of tuning values from LearnTab; if None, uses stored params.
        """
        if img is None or img.size == 0:
            return None

        if params is not None:
            self._params.update(params)
        p = self._params

        overlay = img.copy()

        contour, bbox = detect_terminal(
            img,
            threshold_block_size=p["threshold_block_size"],
            threshold_c=p["threshold_c"],
            min_area_pct=p["min_area_pct"],
            morph_kernel=p["morph_kernel"],
            blur_kernel=p["blur_kernel"],
        )
        if contour is not None:
            self._terminal_bbox = bbox
            self._learned_contour = contour.copy()
            # ── Capture template for rotation-aware matching ──
            x, y, w, h = bbox
            _pad = max(20, min(w, h) // 4)
            tx1 = max(0, x - _pad)
            ty1 = max(0, y - _pad)
            tx2 = min(img.shape[1], x + w + _pad)
            ty2 = min(img.shape[0], y + h + _pad)
            gray_learn = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self._template_gray = gray_learn[ty1:ty2, tx1:tx2].copy()
            self._template_pad = _pad
            # Exact offset from template top-left to terminal centre.
            # Using the true tx1/ty1 (post-clamp) so edge cases are correct.
            cur_cx = x + w / 2.0
            cur_cy = y + h / 2.0
            self._template_center_offset = (cur_cx - tx1, cur_cy - ty1)
            self._template_bbox_size = (float(w), float(h))
            # Record reference centre on the FIRST successful Learn only
            cur_angle = _contour_angle_deg(contour)
            if self._ref_cx is None:
                self._ref_cx = cur_cx
                self._ref_cy = cur_cy
                self._ref_angle = cur_angle
            self._last_dx = cur_cx - self._ref_cx
            self._last_dy = cur_cy - self._ref_cy
            self._last_angle = 0.0
            # ── Draw outline + label ──
            cv2.drawContours(overlay, [contour], -1, _COL_TERMINAL, 2)
            label = f"Template saved  {w} x {h} px"
            ty = max(y - 6, 14)
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.45, 1)
            cv2.rectangle(overlay, (x, ty - th - 2), (x + tw + 4, ty + 2),
                          (20, 20, 30), -1)
            _put(overlay, label, (x + 2, ty), _COL_TERMINAL, scale=0.45)
        else:
            self._terminal_bbox = None
            self._template_gray = None
            _put(overlay, "No terminal detected — adjust sliders",
                 (14, 30), (0, 80, 220), scale=0.46, thickness=2)

        return overlay

    def validate_and_align_object(
        self,
        img: np.ndarray,
        template_threshold: float = 0.35,
        shape_threshold: float = 0.35,
    ) -> Tuple[bool, Optional[np.ndarray], str]:
        """Accept only the learned object, then translate it to the learned centre."""
        if img is None or img.size == 0:
            return False, None, "No image received"
        if self._template_gray is None or self._learned_contour is None:
            return True, img.copy(), "No template learned"

        p = self._params
        contour, bbox = detect_terminal(
            img,
            threshold_block_size=p["threshold_block_size"],
            threshold_c=p["threshold_c"],
            min_area_pct=p["min_area_pct"],
            morph_kernel=p["morph_kernel"],
            blur_kernel=p["blur_kernel"],
        )
        if contour is None or bbox is None:
            return False, None, "Rejected: object contour not found"

        shape_distance = float(
            cv2.matchShapes(self._learned_contour, contour, cv2.CONTOURS_MATCH_I1, 0.0)
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        top_left, _angle, confidence = match_template_rotated(
            gray, self._template_gray
        )
        accepted = (
            top_left is not None
            and confidence >= template_threshold
            and shape_distance <= shape_threshold
        )
        if not accepted:
            return (
                False,
                None,
                f"Rejected: template {confidence:.2f}, shape {shape_distance:.3f}",
            )

        x, y, w, h = bbox
        current_cx = x + w / 2.0
        current_cy = y + h / 2.0
        target_cx = self._ref_cx if self._ref_cx is not None else img.shape[1] / 2.0
        target_cy = self._ref_cy if self._ref_cy is not None else img.shape[0] / 2.0
        matrix = np.float32([
            [1.0, 0.0, target_cx - current_cx],
            [0.0, 1.0, target_cy - current_cy],
        ])
        aligned = cv2.warpAffine(
            img, matrix, (img.shape[1], img.shape[0]),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        )
        return (
            True,
            aligned,
            f"Accepted: template {confidence:.2f}, shape {shape_distance:.3f}",
        )

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode — Classical
    # ──────────────────────────────────────────────────────────────────

    def inspect(
        self,
        img: np.ndarray,
        rois: list,
        enabled_checks: dict = None,
    ) -> Tuple[Optional[np.ndarray], str, list]:
        """Run the inspection pipeline inside each defined ROI only.

        Returns
        -------
        (overlay, status_str, abs_rois)
        abs_rois : list of (x, y, w, h) tuples or None, one per ROI slot.
        """
        if img is None or img.size == 0:
            return None, "No image loaded.", [None, None]

        if enabled_checks is None:
            enabled_checks = {
                "crimp_height": True, "strip_length": True, "strand_count": True,
                "roi": [
                    {"contamination": True, "corrosion": True, "scratch": True},
                    {"wire_presence": True},
                ],
            }

        p = self._params
        overlay = img.copy()
        report: List[str] = []

        # ── Locate terminal: contour detection (always) for angle + position fallback
        # Template matching (when available) gives better position.
        # ──
        term_cx: Optional[float] = None
        term_cy: Optional[float] = None
        contour_angle: float = self._ref_angle   # updated below from minAreaRect

        # Always run contour detection — it is the only reliable source of rotation
        cur_contour, cur_bbox = detect_terminal(
            img,
            threshold_block_size=p["threshold_block_size"],
            threshold_c=p["threshold_c"],
            min_area_pct=p["min_area_pct"],
            morph_kernel=p["morph_kernel"],
            blur_kernel=p["blur_kernel"],
        )
        if cur_contour is not None:
            contour_angle = _contour_angle_deg(cur_contour)

        # Template matching — position AND rotation
        template_confidence: float = 0.0
        tmpl_angle: float = 0.0
        if self._template_gray is not None:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            top_left, tmpl_angle, template_confidence = match_template_rotated(
                img_gray, self._template_gray, angle_range=20, angle_step=2
            )
            if top_left is not None and template_confidence > 0.35:
                ox, oy = self._template_center_offset
                term_cx = float(top_left[0]) + ox
                term_cy = float(top_left[1]) + oy
                orig_w, orig_h = self._template_bbox_size
                self._terminal_bbox = (
                    int(term_cx - orig_w / 2),
                    int(term_cy - orig_h / 2),
                    int(orig_w), int(orig_h),
                )

        # Fallback to contour position if template match failed
        if term_cx is None and cur_contour is not None:
            bx, by, bw, bh = cur_bbox
            term_cx = bx + bw / 2.0
            term_cy = by + bh / 2.0
            self._terminal_bbox = cur_bbox

        # Compute rotation delta.
        # When template confidence is high, the template match angle is more
        # reliable than contour minAreaRect (no 90° ambiguity, sub-degree accuracy).
        if template_confidence > 0.4 and top_left is not None:
            delta_angle = tmpl_angle
        else:
            delta_angle = contour_angle - self._ref_angle
        # Normalise to (-90, 90] to handle the rectangle’s 90° ambiguity
        while delta_angle > 90:  delta_angle -= 180
        while delta_angle <= -90: delta_angle += 180

        if term_cx is not None and self._ref_cx is not None:
            self._last_dx = term_cx - self._ref_cx
            self._last_dy = term_cy - self._ref_cy
        self._last_angle = delta_angle

        # Show match confidence / rotation as text only (no box)
        if template_confidence > 0.25 and term_cx is not None:
            tt_h, tt_w = self._template_gray.shape[:2]
            _put(
                overlay,
                f"Match:{template_confidence:.2f}  Rot:{delta_angle:+.1f}\u00b0",
                (int(term_cx - tt_w / 2), max(int(term_cy - tt_h / 2) - 8, 10)),
                _COL_TERMINAL, scale=0.38,
            )
        elif cur_contour is not None and cur_bbox is not None:
            bx, by = cur_bbox[0], cur_bbox[1]
            _put(overlay, f"Rot:{delta_angle:+.1f}\u00b0",
                 (bx, max(by - 6, 10)), _COL_TERMINAL, scale=0.38)

        # ── Build absolute ROI coords: (cx, cy, w, h, angle_deg) per slot ──
        abs_rois: list = [None, None]
        for idx in range(2):
            rel = self._roi_relative[idx]
            if rel is not None and term_cx is not None:
                rel_cx_px, rel_cy_px, w_px, h_px = rel
                angle_rad = math.radians(delta_angle)
                cos_a = math.cos(angle_rad)
                sin_a = math.sin(angle_rad)
                new_roi_cx = term_cx + rel_cx_px * cos_a - rel_cy_px * sin_a
                new_roi_cy = term_cy + rel_cx_px * sin_a + rel_cy_px * cos_a
                abs_rois[idx] = (new_roi_cx, new_roi_cy, float(w_px), float(h_px), delta_angle)
            elif idx < len(rois) and rois[idx] is not None:
                r = rois[idx]
                abs_rois[idx] = (
                    r.x() + r.width() / 2.0, r.y() + r.height() / 2.0,
                    float(r.width()), float(r.height()), 0.0,
                )

        roi_checks_list = enabled_checks.get("roi", [{}, {}])

        for idx, roi_def in enumerate(abs_rois):
            if roi_def is None:
                continue
            cx_r, cy_r, w_r, h_r, ang_r = roi_def
            # Bounding box for text / badge placement
            x1 = max(0, int(cx_r - w_r / 2))
            y1 = max(0, int(cy_r - h_r / 2))
            x2 = min(img.shape[1], int(cx_r + w_r / 2))
            y2 = min(img.shape[0], int(cy_r + h_r / 2))
            if x2 - x1 <= 2 or y2 - y1 <= 2:
                continue

            # Extract correctly-oriented crop for inspection
            roi_img = _extract_rotated_roi(img, cx_r, cy_r, int(w_r), int(h_r), ang_r)
            if roi_img is None or roi_img.size == 0:
                continue

            roi_defect_checks = roi_checks_list[idx] if idx < len(roi_checks_list) else {}
            self._inspect_region(
                overlay, roi_img,
                roi_cx=cx_r, roi_cy=cy_r, roi_angle=ang_r,
                rx=x1, ry=y1, rw=x2 - x1, rh=y2 - y1,
                label=f"ROI{idx + 1}", report=report, roi_index=idx,
                meas_checks=enabled_checks,
                defect_checks=roi_defect_checks,
            )

        status = "  |  ".join(report) if report else "No active ROIs."
        return overlay, status, abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode — Anomaly Detection (AD)
    # ──────────────────────────────────────────────────────────────────

    def inspect_ad(
        self,
        img: np.ndarray,
        rois: list,
    ) -> Tuple[Optional[np.ndarray], str, list]:
        """Anomaly Detection inspection — placeholder for a future model.

        Currently draws a 'Not Implemented' banner over each active ROI and
        returns a neutral status. Replace the body of this method with the
        actual autoencoder / statistical AD logic when available.

        Returns
        -------
        (overlay, status_str, abs_rois)  — same contract as inspect().
        """
        if img is None or img.size == 0:
            return None, "No image loaded.", [None, None]

        overlay = img.copy()
        abs_rois: list = [None, None]

        for idx, r in enumerate(rois):
            if r is None:
                continue
            cx = r.x() + r.width() / 2.0
            cy = r.y() + r.height() / 2.0
            abs_rois[idx] = (cx, cy, float(r.width()), float(r.height()), 0.0)

            x1, y1 = r.x(), r.y()
            x2, y2 = x1 + r.width(), y1 + r.height()

            # Orange dashed border
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 140, 255), 2)

            # Semi-transparent orange fill
            roi_area = overlay[y1:y2, x1:x2]
            tint = np.zeros_like(roi_area)
            tint[:] = (0, 100, 200)
            cv2.addWeighted(tint, 0.25, roi_area, 0.75, 0, dst=roi_area)

            # Banner text
            lines = ["AD Method", "Not Implemented"]
            for li, line in enumerate(lines):
                _put(overlay, line,
                     (x1 + 4, y1 + 16 + li * 14),
                     (0, 180, 255), scale=0.42, thickness=1)

        return overlay, "AD: Not implemented — model not yet loaded.", abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode — SIAD (Single-Image Anomaly Detection)
    # ──────────────────────────────────────────────────────────────────

    def inspect_siad(
        self,
        img: np.ndarray,
        rois: list,
        engine=None,
        threshold: float = 0.5,
        viz_style: str = "heatmap",
    ) -> Tuple[Optional[np.ndarray], str, list]:
        """EfficientAD student-teacher anomaly detection on each active ROI.

        Parameters
        ----------
        engine    : EfficientADEngine instance owned by SIADTab.
                    When None or not yet trained a placeholder overlay is shown.
        threshold : normalised anomaly score cutoff [0, 1].
        viz_style : how to render anomaly regions — 'heatmap_all', 'heatmap_ng',
                'heatmap+contour', 'heatmap+ellipse', 'heatmap+bbox',
                or 'contour'.
        """
        if img is None or img.size == 0:
            return None, "No image loaded.", [None, None]

        overlay  = img.copy()
        abs_rois: list = [None, None]
        verdicts: list = []
        has_engine = (engine is not None)
        is_trained = bool(has_engine and getattr(engine, "trained", False))

        h_img, w_img = img.shape[:2]
        roi_items = []
        for idx, r in enumerate(rois):
            if r is None:
                continue
            roi_items.append((idx, r.x(), r.y(), r.width(), r.height()))

        # AD fallback: if no ROI is drawn, run on the full frame.
        using_full_frame = False
        if not roi_items:
            roi_items.append((None, 0, 0, w_img, h_img))
            using_full_frame = True

        for idx, x1, y1, w, h in roi_items:
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            if idx is not None:
                abs_rois[idx] = (cx, cy, float(w), float(h), 0.0)

            x2, y2 = x1 + w, y1 + h

            # ── engine not ready → placeholder ────────────────────
            if engine is None or not engine.trained:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 160, 255), 2)
                roi_area = overlay[y1:y2, x1:x2]
                tint = np.zeros_like(roi_area)
                tint[:] = (0, 100, 180)
                cv2.addWeighted(tint, 0.25, roi_area, 0.75, 0, dst=roi_area)
                _put(overlay, "EfficientAD",
                     (x1 + 4, y1 + 16), (0, 200, 255), scale=0.42)
                hint = "Not trained — add images & train"
                if using_full_frame:
                    hint = "Not trained — full-frame mode"
                _put(overlay, hint,
                     (x1 + 4, y1 + 30), (0, 180, 255), scale=0.36)
                verdicts.append(None)
                continue

            # ── run inference ──────────────────────────────────────
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                verdicts.append(None)
                continue

            try:
                amap, score, is_fail = engine.predict(crop, threshold=threshold)
            except Exception as exc:
                _put(overlay, f"AD err: {exc}",
                     (x1 + 4, y1 + 16), (0, 0, 220), scale=0.36)
                verdicts.append(None)
                continue

            # Heat map all displays the map for both PASS and FAIL. Every
            # other anomaly visualization remains restricted to failed images.
            show_heatmap = viz_style == "heatmap_all" or (
                is_fail and viz_style != "contour"
            )
            if show_heatmap:
                heatmap = cv2.applyColorMap(amap, cv2.COLORMAP_JET)
                heatmap = cv2.resize(heatmap, (x2 - x1, y2 - y1))
                roi_area = overlay[y1:y2, x1:x2]
                cv2.addWeighted(
                    heatmap, 0.40, roi_area, 0.60, 0, dst=roi_area
                )

            if is_fail:
                if viz_style not in ("heatmap_all", "heatmap_ng"):
                    draw_anomaly_regions(
                        overlay[y1:y2, x1:x2], amap, viz_style,
                        color=_COL_FAIL,
                    )

            border = _COL_FAIL if is_fail else _COL_PASS
            cv2.rectangle(overlay, (x1, y1), (x2, y2), border, 2)
            verdict_str = "FAIL" if is_fail else "PASS"
            _put(overlay, f"EfficientAD  {verdict_str}",
                 (x1 + 4, y1 + 16), border, scale=0.40)
            _put(overlay, f"quality {score * 100:.1f}%  thr {threshold * 100:.0f}%",
                 (x1 + 4, y1 + 30), (200, 200, 200), scale=0.36)
            verdicts.append(is_fail)

        # ── overall status ─────────────────────────────────────────
        active = [v for v in verdicts if v is not None]
        if not is_trained:
            status = "EfficientAD: model not trained — add good images and train."
        elif not active:
            status = "EfficientAD: no valid ROI prediction (check ROI bounds/image)."
        elif any(active):
            status = "EfficientAD: FAIL — anomaly detected."
        else:
            status = "EfficientAD: PASS — no anomaly detected."

        return overlay, status, abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode — MIAD (Multiple-Image Anomaly Detection)
    # ──────────────────────────────────────────────────────────────────

    def inspect_miad(
        self,
        img: np.ndarray,
        rois: list,
        ref_images: list = None,
        threshold: float = 0.5,
    ) -> Tuple[Optional[np.ndarray], str, list]:
        """Multiple-Image / Multi-View Anomaly Detection — placeholder.

        Replace this body with a real memory-bank or multi-view model
        (e.g. PatchCore memory bank, MVTec-AD multi-view pipeline).

        Parameters
        ----------
        ref_images : list of BGR np.ndarray — good reference images collected
                     via the MIAD tab's reference bank.
        threshold  : float in [0, 1] — anomaly score cutoff (from UI slider).
        """
        if img is None or img.size == 0:
            return None, "No image loaded.", [None, None]

        overlay = img.copy()
        abs_rois: list = [None, None]
        n_refs = len(ref_images) if ref_images else 0

        for idx, r in enumerate(rois):
            if r is None:
                continue
            cx = r.x() + r.width() / 2.0
            cy = r.y() + r.height() / 2.0
            abs_rois[idx] = (cx, cy, float(r.width()), float(r.height()), 0.0)
            x1, y1, x2, y2 = r.x(), r.y(), r.x() + r.width(), r.y() + r.height()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (200, 100, 0), 2)
            roi_area = overlay[y1:y2, x1:x2]
            tint = np.zeros_like(roi_area)
            tint[:] = (160, 80, 0)
            cv2.addWeighted(tint, 0.2, roi_area, 0.8, 0, dst=roi_area)
            _put(overlay, "MIAD", (x1 + 4, y1 + 16), (200, 140, 0), scale=0.42)
            _put(overlay, "Not Implemented", (x1 + 4, y1 + 30),
                 (200, 140, 0), scale=0.42)
            _put(overlay, f"refs: {n_refs}", (x1 + 4, y1 + 44),
                 (200, 140, 0), scale=0.38)

        msg = (f"MIAD: Not implemented — {n_refs} reference image(s) in bank."
               if n_refs else "MIAD: Not implemented — no reference images loaded.")
        return overlay, msg, abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode — AnomalyDINO (DINOv2 kNN memory bank)
    # ──────────────────────────────────────────────────────────────────

    def inspect_anomalydino(
        self,
        img: np.ndarray,
        rois: list,
        engine=None,
        threshold: float = 0.5,
        viz_style: str = "heatmap",
    ) -> Tuple[Optional[np.ndarray], str, list]:
        """AnomalyDINO: DINOv2 patch feature kNN anomaly detection.

        Parameters
        ----------
        engine    : AnomalyDINOEngine owned by MIADTab.
                    When None or untrained a placeholder overlay is shown.
        threshold : normalised quality cutoff [0, 1].
        viz_style : how to render anomaly regions — 'heatmap', 'heatmap+contour',
                    'heatmap+ellipse', 'heatmap+bbox', or 'contour'.
        """
        if img is None or img.size == 0:
            return None, "No image loaded.", [None, None]

        overlay   = img.copy()
        abs_rois: list = [None, None]
        verdicts: list = []
        has_engine = engine is not None
        is_trained = bool(has_engine and getattr(engine, "trained", False))

        h_img, w_img = img.shape[:2]
        roi_items: list = []
        for idx, r in enumerate(rois):
            if r is None:
                continue
            roi_items.append((idx, r.x(), r.y(), r.width(), r.height()))

        using_full_frame = False
        if not roi_items:
            roi_items.append((None, 0, 0, w_img, h_img))
            using_full_frame = True

        for idx, x1, y1, w, h in roi_items:
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            if idx is not None:
                abs_rois[idx] = (cx, cy, float(w), float(h), 0.0)
            x2, y2 = x1 + w, y1 + h

            # ── engine not ready → placeholder ──────────────────────
            if not is_trained:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 170, 0), 2)
                roi_area = overlay[y1:y2, x1:x2]
                tint = np.zeros_like(roi_area)
                tint[:] = (180, 110, 0)
                cv2.addWeighted(tint, 0.25, roi_area, 0.75, 0, dst=roi_area)
                _put(overlay, "AnomalyDINO",
                     (x1 + 4, y1 + 16), (255, 200, 0), scale=0.42)
                hint = ("No memory bank — add images & build"
                        if not using_full_frame
                        else "No memory bank — full-frame mode")
                _put(overlay, hint,
                     (x1 + 4, y1 + 30), (230, 180, 0), scale=0.36)
                verdicts.append(None)
                continue

            # ── run inference ────────────────────────────────────────
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                verdicts.append(None)
                continue

            try:
                amap, score, is_fail = engine.predict(crop, threshold=threshold)
            except Exception as exc:
                _put(overlay, f"DINOv2 err: {exc}",
                     (x1 + 4, y1 + 16), (0, 0, 220), scale=0.36)
                verdicts.append(None)
                continue

            # ── heatmap overlay ──────────────────────────────────────
            heatmap = cv2.applyColorMap(amap, cv2.COLORMAP_JET)
            heatmap = cv2.resize(heatmap, (x2 - x1, y2 - y1))
            roi_area = overlay[y1:y2, x1:x2]
            if viz_style != "contour":
                cv2.addWeighted(heatmap, 0.40, roi_area, 0.60, 0, dst=roi_area)

            # ── anomaly region markers ───────────────────────────────
            mark_color = _COL_FAIL if is_fail else (180, 255, 180)
            draw_anomaly_regions(overlay[y1:y2, x1:x2], amap, viz_style,
                                  color=mark_color)

            border = _COL_FAIL if is_fail else _COL_PASS
            cv2.rectangle(overlay, (x1, y1), (x2, y2), border, 2)
            verdict_str = "FAIL" if is_fail else "PASS"
            _put(overlay, f"AnomalyDINO  {verdict_str}",
                 (x1 + 4, y1 + 16), border, scale=0.40)
            _put(overlay, f"quality {score * 100:.1f}%  thr {threshold * 100:.0f}%",
                 (x1 + 4, y1 + 30), (200, 200, 200), scale=0.36)
            verdicts.append(is_fail)

        # ── overall status ───────────────────────────────────────────
        active = [v for v in verdicts if v is not None]
        if not is_trained:
            status = "AnomalyDINO: no memory bank — add good images and build."
        elif not active:
            status = "AnomalyDINO: no valid ROI prediction (check ROI bounds/image)."
        elif any(active):
            status = "AnomalyDINO: FAIL — anomaly detected."
        else:
            status = "AnomalyDINO: PASS — no anomaly detected."

        return overlay, status, abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Preview helpers (for UI configuration panels)
    # ──────────────────────────────────────────────────────────────────

    def render_wire_preview(self, roi_img: np.ndarray, roi_index: int) -> Optional[np.ndarray]:
        """Return a copy of roi_img with wire tinting and baselines drawn.

        Used by RoiTab 'Current Preview' so the user can tune the threshold
        while seeing exactly how it will look during inspection.
        """
        if roi_img is None or roi_img.size == 0:
            return None
        preview = roi_img.copy()
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        wire_lower = self._roi_defect_params[roi_index].get("wire_lower", 0)
        wire_upper = self._roi_defect_params[roi_index].get("wire_upper", 80)
        wire_mask = (gray >= wire_lower) & (gray <= wire_upper)
        # Restrict wire detection to the hole region only
        hole_mask_stored = self._roi_hole_mask[roi_index]
        if hole_mask_stored is not None:
            hm = cv2.resize(hole_mask_stored, (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            wire_mask = wire_mask & hm
        elif self._roi_edge_mask[roi_index] is not None:
            em = cv2.resize(self._roi_edge_mask[roi_index], (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            wire_mask = wire_mask & ~em
        tint = np.zeros_like(preview)
        tint[wire_mask] = (255, 220, 0)
        cv2.addWeighted(tint, 0.4, preview, 0.6, 0, dst=preview)
        roi_h, roi_w = gray.shape[:2]
        h_frac = self._roi_baseline_h[roi_index]
        if h_frac is not None:
            by_px = int(h_frac * roi_h)
            cv2.line(preview, (0, by_px), (roi_w, by_px), (255, 255, 0), 1)
        v_frac = self._roi_baseline_v[roi_index]
        if v_frac is not None:
            vx_px = int(v_frac * roi_w)
            cv2.line(preview, (vx_px, 0), (vx_px, roi_h), (255, 0, 255), 1)
        return preview

    # ──────────────────────────────────────────────────────────────────
    # Per-region inspection — wire measurement
    # ──────────────────────────────────────────────────────────────────

    def _inspect_region(
        self,
        overlay: np.ndarray,
        roi_img: np.ndarray,
        roi_cx: float, roi_cy: float, roi_angle: float,
        rx: int, ry: int, rw: int, rh: int,
        label: str,
        report: List[str],
        roi_index: int = 0,
        meas_checks: dict = None,
        defect_checks: dict = None,
    ):
        """Measure exposed wire height (H baseline) and thickness (V baseline).

        roi_img   — de-rotated ROI crop in the terminal's local frame.
        roi_cx / roi_cy / roi_angle — ROI centre and orientation in image space,
            used to warp local drawings back into the main overlay.
        rx,ry,rw,rh — axis-aligned bounding box used only for badge / text placement.
        """
        dp = self._roi_defect_params[roi_index]

        # ── Guard: no-wire template must be learned ────────────────────
        if self._roi_no_wire_template[roi_index] is None:
            _put(overlay, "Learn no-wire first",
                 (rx + 2, max(ry + rh // 2 - 6, ry + 4)), (0, 60, 255), scale=0.36)
            badge_rect_tl = (rx, ry + rh - 18)
            badge_rect_br = (rx + 68, ry + rh)
            cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, (15, 15, 25), -1)
            cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, _COL_FAIL, 1)
            _put(overlay, f"{label}:BLOCKED", (rx + 2, ry + rh - 4),
                 _COL_FAIL, scale=0.36, thickness=1)
            report.append(f"{label}: BLOCKED — learn no-wire baseline first")
            return

        # ── Wire detection in de-rotated local frame ───────────────────
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY) if roi_img.ndim == 3 else roi_img
        wire_lower = dp.get("wire_lower", 0)
        wire_upper = dp.get("wire_upper", 80)
        wire_mask = (gray >= wire_lower) & (gray <= wire_upper)

        # Restrict wire detection to the hole region only
        hole_mask_stored = self._roi_hole_mask[roi_index]
        if hole_mask_stored is not None:
            hm = cv2.resize(hole_mask_stored, (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            wire_mask = wire_mask & hm
        elif self._roi_edge_mask[roi_index] is not None:
            # fallback: exclude template body when no hole is defined
            em = cv2.resize(self._roi_edge_mask[roi_index], (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            wire_mask = wire_mask & ~em

        roi_h, roi_w = gray.shape[:2]

        # ── Build local canvas (wire tint + template Canny outline) ────
        local_canvas = roi_img.copy()
        if local_canvas.ndim == 2:
            local_canvas = cv2.cvtColor(local_canvas, cv2.COLOR_GRAY2BGR)

        tint = np.zeros_like(local_canvas)
        tint[wire_mask[:roi_h, :roi_w]] = (255, 220, 0)
        cv2.addWeighted(tint, 0.4, local_canvas, 0.6, 0, dst=local_canvas)

        tmpl = self._roi_no_wire_template[roi_index]
        if tmpl is not None:
            t_res = (cv2.resize(tmpl, (roi_w, roi_h), interpolation=cv2.INTER_AREA)
                     if tmpl.shape[:2] != (roi_h, roi_w) else tmpl)
            edges = cv2.Canny(t_res, 40, 120)
            local_canvas[edges > 0] = (200, 200, 255)

        # ── Warp local canvas back into the full overlay ────────────────
        img_h_f, img_w_f = overlay.shape[:2]
        x1_r = max(0, int(roi_cx - roi_w / 2))
        y1_r = max(0, int(roi_cy - roi_h / 2))
        x2_r = min(img_w_f, x1_r + roi_w)
        y2_r = min(img_h_f, y1_r + roi_h)
        if x2_r > x1_r and y2_r > y1_r:
            ch, cw = y2_r - y1_r, x2_r - x1_r
            temp_f = np.zeros_like(overlay)
            mask_f = np.zeros((img_h_f, img_w_f), dtype=np.uint8)
            temp_f[y1_r:y2_r, x1_r:x2_r] = local_canvas[:ch, :cw]
            mask_f[y1_r:y2_r, x1_r:x2_r] = 255
            M_back = cv2.getRotationMatrix2D((float(roi_cx), float(roi_cy)), -roi_angle, 1.0)
            tw = cv2.warpAffine(temp_f, M_back, (img_w_f, img_h_f),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mw = cv2.warpAffine(mask_f, M_back, (img_w_f, img_h_f),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            overlay[mw > 0] = tw[mw > 0]

        measurements: List[str] = []

        # ── H baseline: exposed wire height (drawn rotated in image frame) ──
        h_frac = self._roi_baseline_h[roi_index]
        if h_frac is not None:
            bly = int(h_frac * roi_h)
            cv2.line(overlay,
                     _roi_pt(0,     bly, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                     _roi_pt(roi_w, bly, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                     (255, 255, 0), 1)

            h_dir = self._roi_baseline_h_dir[roi_index]  # 'up' or 'down'
            wire_rows = np.any(wire_mask[:roi_h, :roi_w], axis=1)
            wire_idxs = np.where(wire_rows)[0]
            if wire_idxs.size > 0:
                if h_dir == 'up':
                    cands = wire_idxs[wire_idxs < bly]
                    wire_edge_y = int(cands[0])  if cands.size > 0 else None   # topmost
                    h_meas = (bly - wire_edge_y) if wire_edge_y is not None else 0
                else:  # 'down'
                    cands = wire_idxs[wire_idxs >= bly]
                    wire_edge_y = int(cands[-1]) if cands.size > 0 else None   # bottommost
                    h_meas = (wire_edge_y - bly) if wire_edge_y is not None else 0
                if wire_edge_y is not None:
                    cv2.line(overlay,
                             _roi_pt(0,     wire_edge_y, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                             _roi_pt(roi_w, wire_edge_y, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                             (0, 255, 200), 1)
                    measurements.append(f"H:{h_meas}px")
                else:
                    measurements.append(f"H:no wire {h_dir}")
            else:
                measurements.append("H:no wire")

        # ── V baseline: exposed wire thickness (drawn rotated in image frame) ──
        v_frac = self._roi_baseline_v[roi_index]
        if v_frac is not None:
            blx = int(v_frac * roi_w)
            cv2.line(overlay,
                     _roi_pt(blx, 0,     roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                     _roi_pt(blx, roi_h, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                     (255, 0, 255), 1)

            v_dir = self._roi_baseline_v_dir[roi_index]  # 'left' or 'right'
            wire_cols = np.any(wire_mask[:roi_h, :roi_w], axis=0)
            wire_col_idxs = np.where(wire_cols)[0]
            if wire_col_idxs.size > 0:
                if v_dir == 'left':
                    cands = wire_col_idxs[wire_col_idxs < blx]
                    edge_col = int(cands[0])  if cands.size > 0 else None   # leftmost
                    v_meas = (blx - edge_col) if edge_col is not None else 0
                else:  # 'right'
                    cands = wire_col_idxs[wire_col_idxs >= blx]
                    edge_col = int(cands[-1]) if cands.size > 0 else None   # rightmost
                    v_meas = (edge_col - blx) if edge_col is not None else 0
                if edge_col is not None:
                    cv2.line(overlay,
                             _roi_pt(edge_col, 0,     roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                             _roi_pt(edge_col, roi_h, roi_cx, roi_cy, roi_w, roi_h, roi_angle),
                             (0, 165, 255), 1)
                    measurements.append(f"V:{v_meas}px")
                else:
                    measurements.append(f"V:no wire {v_dir}")
            else:
                measurements.append("V:no wire")

        # ── Measurement text and badge (axis-aligned, for readability) ─
        for mi, m in enumerate(measurements):
            _put(overlay, m, (rx + 2, ry + (mi + 1) * 13 + 2),
                 (255, 255, 255), scale=0.36)

        has_wire = bool(wire_mask[:roi_h, :roi_w].any())
        badge_color = _COL_PASS if has_wire else _COL_FAIL
        status_txt = "WIRE" if has_wire else "NO WIRE"
        badge_rect_tl = (rx, ry + rh - 18)
        badge_rect_br = (rx + 68, ry + rh)
        cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, (15, 15, 25), -1)
        cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, badge_color, 1)
        _put(overlay, f"{label}:{status_txt}", (rx + 2, ry + rh - 4),
             badge_color, scale=0.36, thickness=1)

        meas_str = "  ".join(measurements) if measurements else "no baselines set"
        report.append(f"{label}: {meas_str}  [{status_txt}]")


def _blend_roi_mask(overlay, mask, rx, ry, rw, rh, color_bgr, alpha=0.5):
    roi_view = overlay[ry:ry + rh, rx:rx + rw]
    tint = np.zeros_like(roi_view)
    tint[mask > 0] = color_bgr
    cv2.addWeighted(tint, alpha, roi_view, 1 - alpha, 0, dst=roi_view)


def _draw_rotated_rect(
    img: np.ndarray,
    cx: float, cy: float,
    w: int, h: int,
    angle_deg: float,
    color,
    thickness: int = 2,
):
    """Draw a rotated rectangle centred at (cx, cy) with given w×h and angle."""
    hw, hh = w / 2.0, h / 2.0
    corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pts = (R @ corners.T).T + np.array([cx, cy])
    cv2.polylines(img, [pts.astype(np.int32)], isClosed=True, color=color, thickness=thickness)


def _roi_pt(x_loc: float, y_loc: float,
            roi_cx: float, roi_cy: float,
            roi_w: float, roi_h: float,
            angle_deg: float) -> tuple:
    """Map a pixel in the de-rotated ROI local frame to original image coordinates.

    The local frame is the image counter-rotated by `angle_deg` around (roi_cx, roi_cy);
    (0,0) is the top-left of the crop, centre is (roi_w/2, roi_h/2).
    """
    dx = x_loc - roi_w / 2.0
    dy = y_loc - roi_h / 2.0
    a = math.radians(-angle_deg)          # invert the rotation
    ca, sa = math.cos(a), math.sin(a)
    return (int(round(roi_cx + dx * ca - dy * sa)),
            int(round(roi_cy + dx * sa + dy * ca)))


def _extract_rotated_roi(
    img: np.ndarray,
    cx: float, cy: float,
    w: int, h: int,
    angle_deg: float,
) -> Optional[np.ndarray]:
    """Extract a w×h pixel crop centred at (cx, cy), counter-rotated so the patch
    is axis-aligned relative to the terminal's local frame."""
    if w <= 0 or h <= 0:
        return None
    # Rotate the whole image by angle_deg around (cx,cy) so the ROI becomes upright
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        img, M, (img.shape[1], img.shape[0]),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    x1 = max(0, int(cx - w / 2))
    y1 = max(0, int(cy - h / 2))
    x2 = min(img.shape[1], int(cx + w / 2))
    y2 = min(img.shape[0], int(cy + h / 2))
    if x2 <= x1 or y2 <= y1:
        return None
    return rotated[y1:y2, x1:x2].copy()




