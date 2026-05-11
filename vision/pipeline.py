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
        self._template_pad: int = 0
        # Reference centre (first successful Learn) — never overwritten
        self._ref_cx: Optional[float] = None
        self._ref_cy: Optional[float] = None
        self._ref_angle: float = 0.0          # minAreaRect angle of the reference contour
        # Last detected transform relative to reference
        self._last_dx: float = 0.0
        self._last_dy: float = 0.0
        self._last_angle: float = 0.0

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
        self._template_pad = 0
        self._terminal_bbox = None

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
            # Record reference centre on the FIRST successful Learn only
            cur_cx = x + w / 2.0
            cur_cy = y + h / 2.0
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

    # ──────────────────────────────────────────────────────────────────
    # Inspect mode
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

        metal_mask, insulation_mask = segment_parts(
            img,
            metal_max_sat=p["metal_max_sat"],
            metal_min_val=p["metal_min_val"],
            ins_min_sat=p["ins_min_sat"],
            ins_min_val=p["ins_min_val"],
        )
        _blend_mask(overlay, metal_mask, _COL_METAL, alpha=0.25)
        _blend_mask(overlay, insulation_mask, _COL_INSULATION, alpha=0.25)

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

        # Template matching — used for position only
        template_confidence: float = 0.0
        if self._template_gray is not None:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            top_left, _tmpl_angle, template_confidence = match_template_rotated(
                img_gray, self._template_gray, angle_range=20, angle_step=2
            )
            if top_left is not None and template_confidence > 0.25:
                tt_h, tt_w = self._template_gray.shape[:2]
                term_cx = top_left[0] + tt_w / 2.0
                term_cy = top_left[1] + tt_h / 2.0
                pad = self._template_pad
                orig_w = tt_w - 2 * pad
                orig_h = tt_h - 2 * pad
                self._terminal_bbox = (
                    int(term_cx - orig_w / 2),
                    int(term_cy - orig_h / 2),
                    orig_w, orig_h,
                )

        # Fallback to contour position if template match failed
        if term_cx is None and cur_contour is not None:
            bx, by, bw, bh = cur_bbox
            term_cx = bx + bw / 2.0
            term_cy = by + bh / 2.0
            self._terminal_bbox = cur_bbox

        # Compute rotation delta from minAreaRect (reliable shape-based angle)
        delta_angle = contour_angle - self._ref_angle
        # Normalise to (-90, 90] to handle the rectangle’s 90° ambiguity
        while delta_angle > 90:  delta_angle -= 180
        while delta_angle <= -90: delta_angle += 180

        if term_cx is not None and self._ref_cx is not None:
            self._last_dx = term_cx - self._ref_cx
            self._last_dy = term_cy - self._ref_cy
        self._last_angle = delta_angle

        # Draw terminal outline / match box
        if template_confidence > 0.25 and term_cx is not None:
            tt_h, tt_w = self._template_gray.shape[:2]
            _draw_rotated_rect(
                overlay, term_cx, term_cy, tt_w, tt_h, delta_angle, _COL_TERMINAL
            )
            _put(
                overlay,
                f"Match:{template_confidence:.2f}  Rot:{delta_angle:+.1f}\u00b0",
                (int(term_cx - tt_w / 2), max(int(term_cy - tt_h / 2) - 8, 10)),
                _COL_TERMINAL, scale=0.38,
            )
        elif cur_contour is not None:
            cv2.drawContours(overlay, [cur_contour], -1, _COL_TERMINAL, 1)
            if cur_bbox is not None:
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

            # Draw rotated ROI box on overlay
            roi_color = (0, 255, 136) if idx == 0 else (0, 140, 255)
            _draw_rotated_rect(overlay, cx_r, cy_r, int(w_r), int(h_r), ang_r, roi_color)

            # Extract correctly-oriented crop for inspection
            roi_img = _extract_rotated_roi(img, cx_r, cy_r, int(w_r), int(h_r), ang_r)
            if roi_img is None or roi_img.size == 0:
                continue

            roi_defect_checks = roi_checks_list[idx] if idx < len(roi_checks_list) else {}
            self._inspect_region(
                overlay, roi_img,
                rx=x1, ry=y1, rw=x2 - x1, rh=y2 - y1,
                label=f"ROI{idx + 1}", report=report, roi_index=idx,
                meas_checks=enabled_checks,
                defect_checks=roi_defect_checks,
            )

        status = "  |  ".join(report) if report else "No active ROIs."
        return overlay, status, abs_rois

    # ──────────────────────────────────────────────────────────────────
    # Per-region inspection
    # ──────────────────────────────────────────────────────────────────

    def _inspect_region(
        self,
        overlay: np.ndarray,
        roi_img: np.ndarray,
        rx: int, ry: int, rw: int, rh: int,
        label: str,
        report: List[str],
        roi_index: int = 0,
        meas_checks: dict = None,
        defect_checks: dict = None,
    ):
        if meas_checks is None:
            meas_checks = {"crimp_height": True, "strip_length": True, "strand_count": True}
        if defect_checks is None:
            defect_checks = {"contamination": True, "corrosion": True, "scratch": True}

        dp = self._roi_defect_params[roi_index]
        text_x = rx + 2
        base_y = max(ry - 2, 10)

        # ── ROI 2: wire presence measurement ──────────────────────────
        if roi_index == 1:
            if defect_checks.get("wire_presence", True):
                gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY) if roi_img.ndim == 3 else roi_img
                wire_thresh = dp.get("wire_thresh", 80)
                min_cov = dp.get("min_coverage_pct", 10)

                wire_mask = gray < wire_thresh
                total_px = gray.size
                wire_px = int(wire_mask.sum())
                coverage = wire_px / total_px * 100.0 if total_px > 0 else 0.0

                # Tint wire pixels on overlay
                roi_view = overlay[ry:ry + rh, rx:rx + rw]
                tint = np.zeros_like(roi_view)
                # Clip wire_mask to match roi_view shape in case of rounding drift
                h_v, w_v = tint.shape[:2]
                wm = wire_mask[:h_v, :w_v]
                tint[wm] = (255, 220, 0)
                cv2.addWeighted(tint, 0.4, roi_view, 0.6, 0, dst=roi_view)

                passed = coverage >= min_cov
                badge_color = _COL_PASS if passed else _COL_FAIL
                status_txt = "PASS" if passed else "FAIL"

                _put(overlay, f"Wire:{coverage:.1f}%", (text_x, max(base_y, 10)),
                     (0, 220, 255), scale=0.38)

                badge_rect_tl = (rx, ry + rh - 18)
                badge_rect_br = (rx + 52, ry + rh)
                cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, (15, 15, 25), -1)
                cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, badge_color, 1)
                _put(overlay, f"{label}:{status_txt}", (rx + 2, ry + rh - 4),
                     badge_color, scale=0.36, thickness=1)

                report.append(
                    f"{label}: Wire={coverage:.1f}% (min {min_cov}%)  "
                    + ("PASS" if passed else "FAIL — insufficient wire")
                )
            else:
                report.append(f"{label}: wire presence check disabled")
            return

        # ── ROI 1 (and any future ROIs): measurements + defect checks ─
        crimp_h     = measure_crimp_height(roi_img) if meas_checks.get("crimp_height", True) else None
        strip_len   = measure_strip_length(roi_img) if meas_checks.get("strip_length", True) else None
        sc_result   = count_strands(roi_img)        if meas_checks.get("strand_count", True) else (None, None)
        strand_count, strand_viz = sc_result

        if strand_viz is not None and strand_viz.sum() > 0:
            roi_view = overlay[ry:ry + rh, rx:rx + rw]
            # Clip strand_viz to roi_view size in case of minor shape drift
            sv = strand_viz[:roi_view.shape[0], :roi_view.shape[1]]
            if sv.shape[:2] == roi_view.shape[:2]:
                cv2.addWeighted(sv, 0.35, roi_view, 0.65, 0, dst=roi_view)

        if crimp_h is not None:
            _put(overlay, f"CrimpH:{crimp_h:.0f}px", (text_x, max(base_y - 28, 10)),
                 (255, 220, 0), scale=0.38)
        if strip_len is not None:
            _put(overlay, f"Strip:{strip_len:.0f}px", (text_x, max(base_y - 14, 22)),
                 (180, 255, 80), scale=0.38)
        if strand_count is not None:
            _put(overlay, f"Strands:{strand_count}", (text_x, max(base_y, 34)),
                 (0, 210, 255), scale=0.38)

        findings: List[str] = []

        if defect_checks.get("contamination", True):
            contam = detect_contamination(
                roi_img,
                dark_thresh=dp["dark_thresh"],
                texture_pct=dp["texture_pct"],
                min_px=dp["contam_min_px"],
            )
            if contam is not None:
                _blend_roi_mask(overlay, contam, rx, ry, rw, rh, _COL_CONTAMINATION)
                findings.append("CONTAMINATION")

        if defect_checks.get("corrosion", True):
            corr = detect_corrosion(
                roi_img,
                min_px=dp["corr_min_px"],
                hue_expand=dp["hue_expand"],
            )
            if corr is not None:
                _blend_roi_mask(overlay, corr, rx, ry, rw, rh, _COL_CORROSION)
                findings.append("CORROSION")

        if defect_checks.get("scratch", True):
            scratch = detect_scratches(
                roi_img,
                min_aspect=dp["min_aspect"],
                min_area=dp["scratch_min_area"],
            )
            if scratch is not None:
                _blend_roi_mask(overlay, scratch, rx, ry, rw, rh, _COL_SCRATCH)
                findings.append("SCRATCH")

        status_txt = "FAIL" if findings else "PASS"
        badge_color = _COL_FAIL if findings else _COL_PASS
        badge_rect_tl = (rx, ry + rh - 18)
        badge_rect_br = (rx + 52, ry + rh)
        cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, (15, 15, 25), -1)
        cv2.rectangle(overlay, badge_rect_tl, badge_rect_br, badge_color, 1)
        _put(overlay, f"{label}:{status_txt}", (rx + 2, ry + rh - 4),
             badge_color, scale=0.36, thickness=1)

        line_parts: List[str] = []
        if crimp_h is not None:
            line_parts.append(f"CrimpH={crimp_h:.0f}px")
        if strip_len is not None:
            line_parts.append(f"Strip={strip_len:.0f}px")
        if strand_count is not None:
            line_parts.append(f"Strands={strand_count}")

        line = f"{label}: " + "  ".join(line_parts) if line_parts else f"{label}:"
        if findings:
            line += "  |  DEFECTS: " + ", ".join(findings)
        report.append(line)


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




