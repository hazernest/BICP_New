import cv2
import numpy as np
from typing import Optional, Tuple, List

from vision.localization import detect_terminal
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
    "dark_thresh":      45,
    "texture_pct":      87,
    "contam_min_px":    60,
    "corr_min_px":      120,
    "hue_expand":       0,
    "min_aspect":       3.5,
    "scratch_min_area": 30,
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
        # Fractional offset from terminal bbox: (dx_frac, dy_frac, w_frac, h_frac)
        # Set when user draws an ROI after running Learn; persists across Reset.
        self._roi_relative: list = [None, None]

    @property
    def terminal_bbox(self):
        return self._terminal_bbox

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

    # ──────────────────────────────────────────────────────────────────
    # Learn mode
    # ──────────────────────────────────────────────────────────────────

    def learn(self, img: np.ndarray, params: dict = None) -> Optional[np.ndarray]:
        """
        Detect the terminal outline and show metal/insulation segmentation.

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

        metal_mask, insulation_mask = segment_parts(
            img,
            metal_max_sat=p["metal_max_sat"],
            metal_min_val=p["metal_min_val"],
            ins_min_sat=p["ins_min_sat"],
            ins_min_val=p["ins_min_val"],
        )
        _blend_mask(overlay, metal_mask, _COL_METAL, alpha=0.35)
        _blend_mask(overlay, insulation_mask, _COL_INSULATION, alpha=0.35)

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
            cv2.drawContours(overlay, [contour], -1, _COL_TERMINAL, 2)
            x, y, w, h = bbox
            label = f"Terminal  {w} x {h} px"
            ty = max(y - 6, 14)
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.45, 1)
            cv2.rectangle(overlay, (x, ty - th - 2), (x + tw + 4, ty + 2),
                          (20, 20, 30), -1)
            _put(overlay, label, (x + 2, ty), _COL_TERMINAL, scale=0.45)
        else:
            self._terminal_bbox = None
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
                    {"contamination": True, "corrosion": True, "scratch": True},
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

        contour, new_bbox = detect_terminal(
            img,
            threshold_block_size=p["threshold_block_size"],
            threshold_c=p["threshold_c"],
            min_area_pct=p["min_area_pct"],
            morph_kernel=p["morph_kernel"],
            blur_kernel=p["blur_kernel"],
        )
        if contour is not None:
            self._terminal_bbox = new_bbox   # refresh for re-projection
            cv2.drawContours(overlay, [contour], -1, _COL_TERMINAL, 1)

        # Build absolute ROI coords: prefer re-projected relative defs
        # (uses latest detected terminal bbox), fall back to passed QRects.
        abs_rois: list = [None, None]
        for idx in range(2):
            rel = self._roi_relative[idx]
            if rel is not None and self._terminal_bbox is not None:
                bx, by, bw, bh = self._terminal_bbox
                dx_f, dy_f, rw_f, rh_f = rel
                abs_rois[idx] = (
                    int(bx + dx_f * bw),
                    int(by + dy_f * bh),
                    int(rw_f * bw),
                    int(rh_f * bh),
                )
            elif idx < len(rois) and rois[idx] is not None:
                r = rois[idx]
                abs_rois[idx] = (r.x(), r.y(), r.width(), r.height())

        roi_checks_list = enabled_checks.get("roi", [{}, {}])

        for idx, xywh in enumerate(abs_rois):
            if xywh is None:
                continue
            ax = max(0, xywh[0])
            ay = max(0, xywh[1])
            aw = min(xywh[2], img.shape[1] - ax)
            ah = min(xywh[3], img.shape[0] - ay)
            if aw <= 2 or ah <= 2:
                continue

            # Store clamped values so caller gets accurate coords
            abs_rois[idx] = (ax, ay, aw, ah)

            roi_color = (0, 255, 136) if idx == 0 else (0, 140, 255)
            cv2.rectangle(overlay, (ax, ay), (ax + aw, ay + ah), roi_color, 2)

            roi_img = img[ay:ay + ah, ax:ax + aw]
            roi_defect_checks = roi_checks_list[idx] if idx < len(roi_checks_list) else {}
            self._inspect_region(
                overlay, roi_img,
                rx=ax, ry=ay, rw=aw, rh=ah,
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

        # ── Measurements (only if checked) ──
        crimp_h     = measure_crimp_height(roi_img) if meas_checks.get("crimp_height", True) else None
        strip_len   = measure_strip_length(roi_img) if meas_checks.get("strip_length", True) else None
        sc_result   = count_strands(roi_img)        if meas_checks.get("strand_count", True) else (None, None)
        strand_count, strand_viz = sc_result

        if strand_viz is not None and strand_viz.sum() > 0:
            roi_view = overlay[ry:ry + rh, rx:rx + rw]
            cv2.addWeighted(strand_viz, 0.35, roi_view, 0.65, 0, dst=roi_view)

        text_x = rx + 2
        base_y = max(ry - 2, 10)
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

        # ── Defect checks (only if checked) ──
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




