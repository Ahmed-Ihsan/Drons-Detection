import math
from pathlib import Path

import pytest

import common
from common import (forecast_label, pointing_angles, require_file, resolve_path,
                    validate_non_negative, validate_positive, validate_range)


def test_default_path_resolves_to_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_path(None, common.DEFAULT_MODEL) == common.DEFAULT_MODEL
    assert common.DEFAULT_MODEL.is_absolute()
    assert common.PROJECT_ROOT in common.DEFAULT_MODEL.parents


def test_explicit_relative_path_resolves_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_path("my_clip.mp4", common.DEFAULT_SOURCE) == tmp_path / "my_clip.mp4"


def test_explicit_absolute_path_kept(tmp_path):
    p = tmp_path / "x.mp4"
    assert resolve_path(str(p), common.DEFAULT_SOURCE) == p


def test_training_run_name_is_shared():
    import train_drone
    args = train_drone.build_parser().parse_args([])
    assert args.name == common.TRAIN_RUN_NAME == "drone_yolo26s_20k"
    assert common.TRAIN_RUN_NAME in str(common.DEFAULT_MODEL)


def test_require_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    assert require_file(f, "thing") == f
    with pytest.raises(FileNotFoundError, match="thing not found"):
        require_file(tmp_path / "missing.txt", "thing")


@pytest.mark.parametrize("value", [0.0, 0.1, 1.0])
def test_validate_range_accepts_bounds(value):
    assert validate_range("--conf", value, 0.0, 1.0) == value


@pytest.mark.parametrize("value", [-0.1, 1.1, math.inf, math.nan])
def test_validate_range_rejects(value):
    with pytest.raises(ValueError):
        validate_range("--conf", value, 0.0, 1.0)


def test_validate_positive_and_non_negative():
    assert validate_positive("--scale", 2.0) == 2.0
    with pytest.raises(ValueError):
        validate_positive("--scale", 0)
    assert validate_non_negative("--lead", 0) == 0
    with pytest.raises(ValueError):
        validate_non_negative("--lead", -1)


def test_pointing_angles_centre_is_zero():
    pan, tilt, err = pointing_angles((320, 180), 640, 360, 60.0)
    assert (pan, tilt, err) == (0.0, 0.0, 0.0)


def test_pointing_angles_edges_and_signs():
    # Right edge: +half the horizontal FOV. Top edge: positive tilt.
    pan, _, _ = pointing_angles((640, 180), 640, 360, 60.0)
    assert pan == pytest.approx(30.0)
    _, tilt, _ = pointing_angles((320, 0), 640, 360, 60.0)
    assert tilt == pytest.approx(60.0 / 640 * 180)
    pan, tilt, err = pointing_angles((0, 360), 640, 360, 60.0)
    assert pan < 0 and tilt < 0 and err == pytest.approx(math.hypot(pan, tilt))


def test_forecast_label_reflects_lead():
    assert forecast_label(1.0) == "1.0 s ahead"
    assert forecast_label(0.5) == "0.5 s ahead"
    assert forecast_label(2.25) == "2.2 s ahead"
