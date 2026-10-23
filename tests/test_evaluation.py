"""Ground-truth integrity and ±1-frame evaluation."""
from __future__ import annotations

import json

import pytest

from evaluation import (GroundTruthError, build_evaluation, compute_absolute_error,
                        validate_ground_truth, within_tolerance, write_evaluation_csv,
                        write_prediction_json)


def test_absolute_error():
    assert compute_absolute_error(42, 42) == 0
    assert compute_absolute_error(43, 42) == 1
    assert compute_absolute_error(10, 20) == compute_absolute_error(20, 10) == 10


def test_tolerance_boundaries():
    assert within_tolerance(0) and within_tolerance(1)
    assert not within_tolerance(2)


class TestGroundTruthValidation:
    def test_absent_label_is_none(self):
        assert validate_ground_truth(None, None) is None

    def test_label_without_provenance_rejected(self):
        with pytest.raises(GroundTruthError):
            validate_ground_truth(1630, None)

    def test_unknown_provenance_rejected(self):
        with pytest.raises(GroundTruthError):
            validate_ground_truth(1630, "copied_from_prediction")

    def test_provenance_without_label_rejected(self):
        with pytest.raises(GroundTruthError):
            validate_ground_truth(None, "manual_visual_inspection")

    def test_out_of_range_rejected(self):
        with pytest.raises(GroundTruthError):
            validate_ground_truth(5000, "manual_visual_inspection", frame_count=2060)

    def test_valid_label(self):
        gt = validate_ground_truth(1620, "manual_visual_inspection", frame_count=2060)
        assert gt == {"frame": 1620, "provenance": "manual_visual_inspection",
                      "label_status": "PROVISIONAL"}
        assert validate_ground_truth(1620, "manual_visual_inspection", 2060,
                                     confirmed=True)["label_status"] == "CONFIRMED"


class TestBuildEvaluation:
    def test_not_provided_never_claims_pass(self):
        ev = build_evaluation(1630, None)
        assert ev["ground_truth_status"] == "NOT_PROVIDED"
        assert ev["evaluation_status"] == "NOT_EVALUATED"
        assert ev["ground_truth_frame"] is None
        assert ev["within_plus_minus_1_frame"] is None

    @pytest.mark.parametrize("gt,status,err", [(1630, "PASS", 0), (1631, "PASS", 1),
                                               (1629, "PASS", 1), (1632, "FAIL", 2)])
    def test_pass_fail(self, gt, status, err):
        ev = build_evaluation(1630, {"frame": gt, "provenance": "manual_visual_inspection"})
        assert ev["evaluation_status"] == status
        assert ev["absolute_frame_error"] == err
        assert isinstance(ev["absolute_frame_error"], int)

    def test_no_prediction(self):
        ev = build_evaluation(None, {"frame": 10, "provenance": "manual_visual_inspection"})
        assert ev["evaluation_status"] == "NOT_EVALUATED_NO_PREDICTION"
        assert ev["within_plus_minus_1_frame"] is None


def _record(ev):
    return {"input_video": "v.mp4", "evaluation": ev,
            "prediction": {"frame": 1630, "method": "E_hybrid"},
            "confidence": {"category": "MEDIUM"}}


def test_evaluation_csv_removed_without_ground_truth(tmp_path):
    stale = tmp_path / "evaluation.csv"
    stale.write_text("video,ground_truth_frame\nv,1032\n")
    assert write_evaluation_csv(_record(build_evaluation(1630, None)), stale) is None
    assert not stale.exists(), "a stale PASS claim must not survive"


def test_evaluation_csv_written_with_provenance(tmp_path):
    out = tmp_path / "evaluation.csv"
    ev = build_evaluation(1630, {"frame": 1629, "provenance": "manual_visual_inspection"})
    write_evaluation_csv(_record(ev), out)
    text = out.read_text()
    assert "manual_visual_inspection" in text and "1629" in text


def test_prediction_json_rejects_nan(tmp_path):
    with pytest.raises(ValueError):
        write_prediction_json({"x": float("nan")}, tmp_path / "p.json")
    write_prediction_json({"x": None}, tmp_path / "p.json")
    assert json.loads((tmp_path / "p.json").read_text()) == {"x": None}


def test_provisional_label_is_reported_as_provisional():
    ev = build_evaluation(1626, {"frame": 1626, "provenance": "manual_visual_inspection",
                                 "label_status": "PROVISIONAL"})
    assert ev["evaluation_status"] == "PASS"
    assert ev["label_status"] == "PROVISIONAL" and "not a validated" in ev["note"]
    assert ev["ground_truth_provenance"] == "manual_visual_inspection"


def test_label_is_independent_of_prediction():
    """The ground-truth field always carries the supplied label, never the prediction."""
    ev = build_evaluation(1630, {"frame": 1626, "provenance": "manual_visual_inspection",
                                 "label_status": "PROVISIONAL"})
    assert ev["ground_truth_frame"] == 1626
    assert ev["absolute_frame_error"] == 4 and ev["evaluation_status"] == "FAIL"


def test_evaluation_csv_records_label_status(tmp_path):
    out = tmp_path / "evaluation.csv"
    ev = build_evaluation(1626, {"frame": 1626, "provenance": "manual_visual_inspection",
                                 "label_status": "PROVISIONAL"})
    rec = {"input_video": "v.mp4", "evaluation": ev,
           "prediction": {"frame": 1626, "method": "E_hybrid"}, "confidence": {"category": "MEDIUM"}}
    write_evaluation_csv(rec, out)
    assert "PROVISIONAL" in out.read_text()
