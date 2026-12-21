"""Synthetic tests for evaluate_tracking: every expected value known by hand."""

import pytest

from evaluate_tracking import (hota, idf1, load_tracks, matched_id_switches,
                               summary_metrics)


def rows(spec, w=20.0, h=20.0):
    """spec: list of (frame, id, cx, cy)."""
    return [{"frame": f, "id": i, "cx": float(x), "cy": float(y),
             "w": w, "h": h, "conf": 0.9} for f, i, x, y in spec]


def test_summary_coverage_and_segments():
    # id 1 on frames 0-2 and 5-6 (one gap), id 2 on frame 5; 10 frames total
    pred = rows([(0, 1, 0, 0), (1, 1, 1, 0), (2, 1, 2, 0),
                 (5, 1, 5, 0), (5, 2, 50, 50), (6, 1, 6, 0)])
    m = summary_metrics(pred, total_frames=10)
    assert m["frames_with_detection"] == 5
    assert m["coverage_pct"] == 50.0
    assert m["track_ids"] == 2
    assert m["segments"] == 3          # id1 twice + id2 once
    assert m["segments_per_id"] == 1.5
    assert m["track_length_max"] == 5
    assert m["track_length_median"] == 3.0


def test_summary_identity_transitions_single_target():
    pred = rows([(0, 1, 0, 0), (1, 1, 0, 0), (2, 2, 0, 0), (4, 2, 0, 0), (5, 3, 0, 0)])
    m = summary_metrics(pred, total_frames=6)
    assert m["identity_transitions_single_target"] == 2
    assert m["coverage_pct"] == pytest.approx(83.33)


def test_load_tracks_pointing_csv_empty_ids(tmp_path):
    p = tmp_path / "pointing.csv"
    p.write_text("frame,track_id,conf,cx,cy,pan_deg,tilt_deg\n"
                 "0,1,0.8,10,20,0,0\n1,,,,,,\n2,1,0.7,12,20,0,0\n")
    loaded = load_tracks(p)
    assert [r["frame"] for r in loaded] == [0, 2]
    assert loaded[0]["w"] is None  # pointing CSVs have no box size


def test_idf1_perfect():
    gt = rows([(t, 1, t * 5, 0) for t in range(10)])
    pred = rows([(t, 7, t * 5, 0) for t in range(10)])  # different id label is fine
    m = idf1(gt, pred)
    assert m["idf1"] == 1.0 and m["idtp"] == 10


def test_idf1_identity_switch_halfway():
    gt = rows([(t, 1, 0, 0) for t in range(10)])
    pred = rows([(t, 1 if t < 5 else 2, 0, 0) for t in range(10)])
    m = idf1(gt, pred)
    # best assignment keeps 5 frames: IDTP=5, IDFP=5, IDFN=5 -> 10/20
    assert m["idtp"] == 5
    assert m["idf1"] == 0.5


def test_idf1_missed_and_false():
    gt = rows([(t, 1, 0, 0) for t in range(10)])
    pred = rows([(t, 1, 0, 0) for t in range(8)] + [(8, 2, 500, 500), (9, 2, 500, 500)])
    m = idf1(gt, pred)
    assert m["idtp"] == 8 and m["idfp"] == 2 and m["idfn"] == 2
    assert m["idf1"] == pytest.approx(16 / 20)


def test_idf1_centre_distance_without_boxes():
    gt = rows([(t, 1, t * 10, 0) for t in range(5)], w=None, h=None)
    near = rows([(t, 1, t * 10 + 5, 0) for t in range(5)], w=None, h=None)
    far = rows([(t, 1, t * 10 + 100, 0) for t in range(5)], w=None, h=None)
    assert idf1(gt, near, max_dist=30)["idf1"] == 1.0
    assert idf1(gt, far, max_dist=30)["idf1"] == 0.0


def test_hota_perfect():
    gt = rows([(t, 1, t * 5, 0) for t in range(10)])
    pred = rows([(t, 3, t * 5, 0) for t in range(10)])
    m = hota(gt, pred)
    assert m["hota"] == 1.0 and m["deta"] == 1.0 and m["assa"] == 1.0


def test_hota_identity_switch_halfway():
    gt = rows([(t, 1, 0, 0) for t in range(10)])
    pred = rows([(t, 1 if t < 5 else 2, 0, 0) for t in range(10)])
    m = hota(gt, pred)
    # DetA=1, AssA=5/(5+5)=0.5 at every alpha -> HOTA=sqrt(0.5)
    assert m["deta"] == 1.0
    assert m["assa"] == 0.5
    assert m["hota"] == pytest.approx(0.7071, abs=1e-4)


def test_hota_requires_boxes():
    gt = rows([(0, 1, 0, 0)], w=None, h=None)
    with pytest.raises(ValueError):
        hota(gt, gt)


def test_matched_id_switches():
    ref = rows([(t, 1, t * 10, 0) for t in range(6)])
    pred = rows([(t, 1 if t < 3 else 2, t * 10, 0) for t in range(6)]
                + [(t, 9, 900, 900) for t in range(6)])  # far distractor ignored
    m = matched_id_switches(pred, ref)
    assert m["matched_frames"] == 6
    assert m["matched_id_switches"] == 1
    assert m["matched_track_ids"] == 2
