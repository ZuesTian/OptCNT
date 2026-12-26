import csv
import io
import json

import cv2
import numpy as np
import pytest

from src.core.models import CNTMeasurement
from src.webapp.optical_review import axis_details, axial_summary, optical_review
from src.webapp.serialization import analysis_csv_bytes, analysis_json_bytes, analysis_report_bytes


def line(i, x=20, y=10, dx=20, dy=0):
    mask = np.zeros((64, 64), np.uint8)
    cv2.line(mask, (2, 2), (2+dx, 2+dy), 255, 1)
    contour = np.array([[[x,y]], [[x+dx, y+dy]]], np.int32)
    length = float(np.hypot(dx, dy))
    return CNTMeasurement(id=i, length_pixels=length, length_um=.1*length, contour=contour,
                          skeleton=mask, skeleton_bbox=(x-2, y-2), width_median_um=.5)


def review_result(items, roi=None, scale="manual"):
    result = {"measurements": items, "analysis_roi": roi,
              "scale_status": {"source":scale, "um_per_pixel": .1}}
    result["optical_review"], result["_optical_axes"] = optical_review(result, (150, 200, 3))
    return result


@pytest.mark.parametrize("dx, dy, angle", [(20, 0, 0), (0, 55, 90), (52, 52, 45), (52, 30, 30)])
def test_skeleton_pca_in_original_pixels(dx, dy, angle):
    row = axis_details(line(1, dx=dx, dy=dy), (0, 0, 200, 150))
    assert row["axis_deg"] == pytest.approx(angle, abs=.3)
    assert row["axis_anisotropy"] > .99 and row["axis_reason"] == "ok"


def test_periodic_reversal_and_orthogonal_mixture():
    equal = axial_summary(np.array([0., 90.]), np.array([1., 1.]))
    assert abs(equal["factor"]) < 1e-14 and equal["angle_deg"] is None
    assert equal["fractions"][0] == equal["fractions"][9] == .5
    weighted = axial_summary(np.array([0., 90.]), np.array([10., 30.]))
    assert weighted["factor"] == pytest.approx(.5)
    assert weighted["angle_deg"] == pytest.approx(90)
    assert weighted["effective_n"] == pytest.approx(1.6)
    wrap = axial_summary(np.array([1., 179.]), np.array([1., 1.]))
    assert 0 <= wrap["angle_deg"] < 180
    assert wrap["factor"] > .999 and abs(np.sin(np.radians(wrap["angle_deg"]))) < 1e-12


def test_roi_edges_use_global_coordinates_and_retain_detected_objects():
    roi = {"name":"R", "x":20, "y":10, "width":60, "height":65}
    items = [line(1,20,34), line(2,29,10), line(3,59,15), line(4,32,74), line(5,27,15)]
    data = review_result(items,roi)
    assert [a["edge_contact"] for a in data["_optical_axes"].values()] == [True]*4 + [False]
    review = data["optical_review"]
    assert review["edge_n"] == 4 and review["interior"]["n"] == 1
    assert review["all"]["n"] == len(items) == 5
    assert review["all"]["length_um"]["median_ci95"] is None
    assert all(not a["edge_contact"] for a in review_result(items)["_optical_axes"].values())


def test_ambiguous_and_short_axes_are_not_directions():
    item = line(1)
    item.skeleton = np.ones((20,20), np.uint8)
    report = review_result([item, line(2,dx=2)],scale="fallback_default")
    assert report["_optical_axes"][1]["axis_reason"] == "isotropic"
    assert report["_optical_axes"][2]["axis_reason"] == "short"
    group = report["optical_review"]["all"]
    assert group["n"] == 2 and group["axis_n"] == 0
    assert group["by_length"]["factor"] is None
    assert any("默认" in warning for warning in report["optical_review"]["warnings"])
    empty = review_result([])["optical_review"]["all"]
    assert empty["width_um"]["median"] is None and empty["axis_n"] == 0


def test_repeatable_bootstrap_and_exports_do_not_change_the_underlying_measurements():
    items = [line(i, dx=10+i) for i in range(21)]
    data = review_result(items)
    assert data["optical_review"] == review_result(items)["optical_review"]
    group = data["optical_review"]["all"]
    length = group["length_um"]
    assert length["median"] == 2.
    low, high = length["median_ci95"]
    assert 1. <= low < 2. < high <= 3.
    assert group["width_um"]["median_ci95"] == [.5,.5]
    assert json.loads(analysis_json_bytes(data))["measurements"][0]["axis_deg"] == 0
    rows = list(csv.reader(io.StringIO(analysis_csv_bytes(data).decode("utf-8-sig"))))
    assert len(rows) == 22 and rows[1][-1] == "ok" and rows[1][-5] == "0.0000"
    assert "等权二维取向因子 1.0000" in analysis_report_bytes(data).decode("utf-8")
    assert items[0].length_um == 1. and items[-1].length_um == 3.
