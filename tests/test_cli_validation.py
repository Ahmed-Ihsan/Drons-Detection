"""CLI parsing/validation and target selection, without torch/ultralytics."""

import pytest

import predict_motion
import prepare_dataset
import track_drone
import track_hud
import train_drone


class FakeArray:
    def __init__(self, values):
        self._values = values

    def int(self):
        return FakeArray([int(v) for v in self._values])

    def tolist(self):
        return list(self._values)


class FakeBoxes:
    def __init__(self, ids, confs, xyxy):
        self.id = FakeArray(ids) if ids is not None else None
        self.conf = FakeArray(confs)
        self.xyxy = FakeArray(xyxy)

    def __len__(self):
        return len(self.conf.tolist())


def test_pick_target_empty():
    assert track_hud.pick_target(FakeBoxes([], [], []), None) is None


def test_pick_target_keeps_previous_id():
    boxes = FakeBoxes([1, 2], [0.9, 0.5], [[0, 0, 10, 10], [20, 20, 30, 30]])
    assert track_hud.pick_target(boxes, prev_id=2)[0] == 2


def test_pick_target_falls_back_to_most_confident():
    boxes = FakeBoxes([1, 2], [0.4, 0.9], [[0, 0, 10, 10], [20, 20, 30, 30]])
    tid, conf, _ = track_hud.pick_target(boxes, prev_id=99)
    assert (tid, conf) == (2, 0.9)


def test_pick_target_without_tracker_ids():
    boxes = FakeBoxes(None, [0.3, 0.8], [[0, 0, 10, 10], [20, 20, 30, 30]])
    assert track_hud.pick_target(boxes, prev_id=None)[0] == -1


def test_track_hud_defaults_resolve_inside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # defaults must not depend on cwd
    args = track_hud.parse_args([])
    assert args.model.is_file() and args.source.is_file() and args.tracker.is_file()


@pytest.mark.parametrize("argv", [
    ["--conf", "1.5"],
    ["--conf", "-0.1"],
    ["--hfov", "2"],
    ["--hfov", "270"],
    ["--lead", "-1"],
    ["--scale", "0"],
    ["--model", "no_such_model.pt"],
    ["--source", "no_such_video.mp4"],
    ["--tracker", "no_such.yaml"],
])
def test_track_hud_rejects_bad_input(argv):
    with pytest.raises(SystemExit):
        track_hud.parse_args(argv)


def test_track_drone_defaults_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = track_drone.parse_args([])
    assert args.model.is_file()
    with pytest.raises(SystemExit):
        track_drone.parse_args(["--conf", "2"])


def test_train_defaults_name_and_missing_data():
    # Default run name matches the tracking scripts (checked in test_common);
    # the dataset YAML is absent in a fresh clone, so parsing must say so
    # clearly instead of crashing inside Ultralytics.
    if not train_drone.DEFAULT_DATA.is_file():
        with pytest.raises(SystemExit):
            train_drone.parse_args([])
    with pytest.raises(SystemExit):
        train_drone.parse_args(["--epochs", "0"])
    with pytest.raises(SystemExit):
        train_drone.parse_args(["--name", "a/b"])


def test_predict_motion_defaults_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = predict_motion.parse_args([])
    assert all(v.is_file() for v in args.tune_on + args.source)
    with pytest.raises(SystemExit):
        predict_motion.parse_args(["--horizons", "-1"])
    with pytest.raises(SystemExit):
        predict_motion.parse_args(["--source", "no_such_video.mp4"])


def test_prepare_dataset_help_and_stray_args():
    with pytest.raises(SystemExit):
        prepare_dataset.main(["--nonsense"])
