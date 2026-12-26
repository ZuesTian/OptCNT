"""Per-field audit of measured optical features; never mutate the detection set."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from ..core.models import CNTMeasurement


MIN_AXIS_PIXELS = 5
MIN_ANISOTROPY = 0.5
BOOTSTRAP_RUNS = 500
BOOTSTRAP_MIN = 10
BOOTSTRAP_MAX = 5000


def _axial_degrees(radians: float) -> float:
    angle = math.degrees(radians) % 180.
    # A tiny negative roundoff in a horizontal axis can wrap to exactly 180.
    return angle if angle < 180 else 0.


def axis_details(item: CNTMeasurement, rect: tuple[int, int, int, int]) -> dict:
    """PCA of the retained skeleton pixels. The contour and bbox are global."""
    x, y, width, height = rect
    a, b, w, h = cv2.boundingRect(np.asarray(item.contour, dtype=np.int32))
    touch = a <= x or b <= y or a + w >= x + width or b + h >= y + height
    row = dict(edge_contact=bool(touch), axis_deg=None, axis_anisotropy=None,
               skeleton_pixels=0, axis_reason="short")
    if item.skeleton is None or not item.skeleton.size:
        return row
    # Moments avoid allocating a second dense pixel-coordinate matrix.
    m = cv2.moments(item.skeleton.astype(np.uint8, copy=False), binaryImage=True)
    row["skeleton_pixels"] = int(m["m00"])
    if m["m00"] < MIN_AXIS_PIXELS:
        return row
    xx, yy, xy = m["mu20"], m["mu02"], m["mu11"]
    if xx + yy <= 0:
        return row
    contrast = min(1., math.hypot(xx - yy, 2 * xy)/(xx + yy))
    row["axis_anisotropy"] = contrast
    if contrast < MIN_ANISOTROPY:
        row["axis_reason"] = "isotropic"
    else:
        row["axis_deg"] = _axial_degrees(.5 * math.atan2(2 * xy, xx - yy))
        row["axis_reason"] = "ok"
    return row


def axial_summary(angles: np.ndarray, weights: np.ndarray) -> dict:
    """Invariant to reversing the path; the 18 bins are half-open on [0, 180)."""
    if not angles.size or weights.sum() <= 0:
        return dict(factor=None, angle_deg=None, effective_n=0., fractions=[0.] * 18)
    weights = weights / weights.sum()
    z = np.sum(weights * np.exp(2j * np.radians(angles)))
    bins = np.histogram(angles, bins=np.linspace(0., 180., 19), weights=weights)[0]
    factor = min(1., float(abs(z)))
    return dict(factor=factor, angle_deg=_axial_degrees(.5 * np.angle(z)) if factor >= .05 else None,
                effective_n=float(1./(weights @ weights)), fractions=bins.tolist())


def _summary(values: list[Optional[float]]) -> dict:
    a = np.array([v for v in values if v is not None and math.isfinite(v) and v > 0], dtype=float)
    result = dict(n=int(a.size), p10=None, median=None, p90=None, median_ci95=None)
    if not a.size:
        return result
    q = np.percentile(a, [10, 50, 90])
    result.update(p10=float(q[0]), median=float(q[1]), p90=float(q[2]))
    if BOOTSTRAP_MIN <= a.size <= BOOTSTRAP_MAX:
        # Stable seed, small blocks to cap peak memory even for a dense field.
        rng = np.random.default_rng(20261227)
        medians = []
        for _ in range(BOOTSTRAP_RUNS // 20):
            draws = rng.choice(a, size=(20, a.size))
            medians.extend(np.median(draws, axis=1, overwrite_input=True))
        result["median_ci95"] = np.percentile(medians, [2.5, 97.5]).tolist()
    return result


def _cohort(items: list[CNTMeasurement], axes: dict) -> dict:
    usable = [m for m in items if axes[m.id]["axis_deg"] is not None and m.length_pixels > 0]
    angles = np.array([axes[m.id]["axis_deg"] for m in usable])
    weights = np.array([m.length_pixels for m in usable])
    return dict(n=len(items), axis_n=len(usable),
                by_object=axial_summary(angles, np.ones_like(angles)),
                by_length=axial_summary(angles, weights),
                length_um=_summary([m.length_um for m in items]),
                width_um=_summary([m.width_median_um for m in items]))


def optical_review(result: dict, image_shape: tuple) -> tuple[dict, dict]:
    """Evaluate all and non-edge cohorts on the exact image or analysis ROI."""
    items = result["measurements"]
    roi = result.get("analysis_roi")
    rect = (roi["x"], roi["y"], roi["width"], roi["height"]) if roi else (0, 0, image_shape[1], image_shape[0])
    axes = {item.id: axis_details(item, rect) for item in items}
    interior = [item for item in items if not axes[item.id]["edge_contact"]]
    full = _cohort(items, axes)
    inside = _cohort(interior, axes) if len(interior) != len(items) else full
    scale = result.get("scale_status") or {}
    unit = scale.get("um_per_pixel")
    warnings = []
    if scale.get("source") in ("unset", "fallback_default", None):
        warnings.append("比例尺未确认，微米值使用默认换算。请先标定再作尺寸比较。")
    elif scale.get("source") == "auto_detected":
        warnings.append("自动识别标尺的像素跨度后使用预设物理长度，请复核原图标注。")
    if not items:
        warnings.append("没有符合检测条件的对象。请核对 ROI、预处理和尺寸筛选。")
    if len(items) != len(interior):
        warnings.append(f"{len(items)-len(interior)} 个对象触及分析边界，长度可能截短。可切换为不触边对象复核。")
    if full["axis_n"] < len(items):
        warnings.append(f"{len(items)-full['axis_n']} 个对象的骨架过短或方向不明确，仅从取向统计中剔除。")
    if unit and full["width_um"]["median"] and full["width_um"]["median"] < 4 * unit:
        warnings.append("典型表观宽度小于 4 像素，请复核分辨率与阈值。")
    return dict(bounds_px=list(rect), all=full, interior=inside,
                edge_n=len(items)-len(interior), warnings=warnings,
                settings=dict(min_skeleton_pixels=MIN_AXIS_PIXELS, min_axis_anisotropy=MIN_ANISOTROPY,
                              bootstrap_runs=BOOTSTRAP_RUNS, bootstrap_min=BOOTSTRAP_MIN,
                              bootstrap_max=BOOTSTRAP_MAX, bootstrap_seed=20261227,
                              bin_edges_deg=list(range(0,181,10)))), axes
