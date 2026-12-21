# CVrobot

> This is the [j7i4/Drons-Detection](https://github.com/j7i4/Drons-Detection) fork of
> [Ahmed-Ihsan/Drons-Detection](https://github.com/Ahmed-Ihsan/Drons-Detection); all credit for
> the original project goes to its author.

Finds a drone in a camera feed, keeps track of it, and predicts where it will be a second from now,
so a pan/tilt robot can aim at where the drone is going rather than where it was.

![Tracking display: the boresight at centre, the drone in an amber reticle, the white forecast line ending in a dashed 90% region, and pan/tilt readouts along the bottom](docs/media/hud_demo.gif)

*Real output of `track_hud.py` on `drone_short_1.mp4`. Amber is what the camera measured, white is the
1-second forecast, and the dashed circle is where the drone should be 9 times out of 10.*

| Detection, test split | Tracking, long video | Forecast error, 0.5 s ahead |
|---|---|---|
| **0.921** mAP50 on 8,348 images | Drone held in **97.6%** of 7,201 frames | **7.9 px** median, under half the no-motion baseline |

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[YOLO26s<br/>drone detector]
    B --> C[BoT-SORT<br/>tracker]
    C --> D[Kalman filter<br/>constant velocity]
    E[Camera motion<br/>optical flow + RANSAC] --> D
    D --> F[Tracking display<br/>and pointing CSV]
    D -.planned.-> G[Pan/tilt gimbal<br/>CVR-001]
```

1. **Detect.** YOLO26s is retrained on the Seraphim drone dataset. The stock COCO model never says
   "drone": on the same video it reports airplanes, kites, birds and cows.
2. **Track.** BoT-SORT keeps one identity per drone. Lost tracks are held for 5 seconds because small,
   distant drones blink in and out of detection.
3. **Forecast.** A constant-velocity Kalman filter predicts the drone's position. Camera shake is removed
   first, so the filter sees the drone's motion and not the camera's.
4. **Point.** Each frame gets a pan and tilt error in degrees, written to CSV and drawn on the display.
   On the gimbal those angles become servo commands.

## Quick start

Python 3.12 is recommended; an NVIDIA GPU makes tracking and training much faster but is not
required to install or run the code. The trained weights are in the repo, so tracking works
without training anything. `track_hud.py` also needs **ffmpeg** on your PATH (a system package,
e.g. `sudo apt install ffmpeg` or `sudo pacman -S ffmpeg`) to re-encode its output video.

```bash
git clone https://github.com/j7i4/Drons-Detection.git
cd Drons-Detection
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

Install options:

- `requirements.txt` — direct dependencies with version ranges; installs on CPU-only machines
  (Ultralytics pulls in PyTorch, which is large).
- `requirements-cuda.txt` — the original author's exact pinned CUDA environment, kept for
  reproducing the published results on an NVIDIA machine.
- `requirements-dev.txt` — lightweight environment (no PyTorch) for the unit tests:
  `python -m pytest`. Heavy imports are lazy, so `--help`, input validation, and the tests all
  work in this environment.

Default paths (model, sample videos, tracker config) resolve relative to the project directory,
so the scripts can be run from any working directory; paths you pass explicitly are resolved
relative to your current directory as usual.

Render the tracking display for a video (written to `results/<name>_hud.mp4`):

```bash
python track_hud.py --source videos/drone_short_1.mp4
```

Point it at your own footage and tell it the camera's field of view so the angles come out right:

```bash
python track_hud.py --source my_clip.mp4 --hfov 22.2 --lead 0.5 --show
```

## Scripts

| Script | What it does | Writes |
|---|---|---|
| [`track_hud.py`](track_hud.py) | Detects, tracks **all** targets and forecasts the primary, then draws the tracking display | `results/<name>_hud.mp4`, `_hud_pointing.csv`, `_hud_tracks.csv` |
| [`track_drone.py`](track_drone.py) | Plain detection and tracking with standard boxes | `runs/track/drone/`, `<name>_tracks.csv` |
| [`predict_motion.py`](predict_motion.py) | Tunes the forecast on two clips and scores it on two others | `results/prediction_eval.csv` |
| [`train_drone.py`](train_drone.py) | Retrains YOLO26s on the drone dataset; `--resume` continues a run | `runs/drone/<name>/` |
| [`prepare_dataset.py`](prepare_dataset.py) | Unpacks the dataset zips and builds the train, val and test lists | `datasets/seraphim/seraphim.yaml` |
| [`examples/segment_video.py`](examples/segment_video.py) | General YOLO instance segmentation on any video (standalone example, not part of the drone pipeline) | `runs/segment/` |

Useful options for `track_hud.py`:

| Option | Default | Meaning |
|---|---|---|
| `--hfov` | `60` | Camera horizontal field of view in degrees, used to turn pixels into angles |
| `--lead` | `1.0` | How far ahead the forecast is drawn, in seconds. `0` turns it off |
| `--trail-s` | `1.5` | Length of the measured trail, in seconds (converted with the video FPS; `--trail` frames still works) |
| `--q` | `1.0` | Kalman process noise, as tuned by `predict_motion.py` |
| `--tracker` | `configs/botsort_drone.yaml` | Tracker settings. `configs/bytetrack_drone.yaml` is the alternative |
| `--scale` | `2.0` | Output resolution as a multiple of the source |
| `--show` | off | Show frames live while rendering. Press `q` to stop |
| `--primary-id` | off | Pin this track ID as the primary target whenever it is alive |
| `--lost-timeout-s` | `5.0` | Seconds a lost track's state is kept for re-linking |
| `--tracker-buffer-s` | `5.0` | Tracker lost-track buffer in seconds, written into a generated config as frames at the video FPS |

### Multiple targets and the primary

Every track ID keeps its own Kalman filter, trail and readout
(`tracking_state.py`), and all active targets are drawn: the **primary**
in amber with the pointing vector and forecast, secondary targets muted
with an ID/confidence tag and no forecast. The primary is sticky — a
challenger must beat its confidence by `--challenger-margin` (default
0.15) sustained for `--challenger-sustain-s` (default 0.5 s) to take
over, so one high-confidence false detection cannot steal the target; if
the primary is lost for more than `--primary-grace-s` (default 1 s), the
best visible target takes over. `--primary-id` pins a manual choice.

If a track disappears and a new ID appears within `--lost-timeout-s`
near its predicted position with a similar box size, the old state
(filter, trail, primary status) is re-linked to the new ID instead of
starting over. All durations are in seconds and converted with the
actual FPS, so behaviour matches at 30 and 60 fps.

ReID (`with_reid` in `configs/botsort_drone.yaml`) stays **off** by
default: there is no measurement yet that it reduces ID switches on this
footage. Enable it in the config to try, and measure with
`evaluate_tracking.py` before making it the default.

The pointing CSV has one row per frame for the primary target:
`frame, track_id, conf, cx, cy, pan_deg, tilt_deg` (empty fields while the
primary is lost), so `predict_motion.py` reads it unchanged. The tracks
CSV has one row per target seen: `frame, track_id, is_primary, conf, cx,
cy, pan_deg, tilt_deg`, for multi-target analysis.

## Results

### Detection

YOLO26s fine-tuned from COCO weights on 19,000 Seraphim images for 50 epochs (3.2 hours on an
RTX 4060 Laptop GPU). Scored on the official test split of 8,348 images containing 8,625 drones.

| mAP50 | mAP50-95 | Precision | Recall | Speed |
|---|---|---|---|---|
| 0.921 | 0.655 | 0.952 | 0.880 | 5.5 ms per image |

<img src="runs/drone/drone_yolo26s_20k_test/BoxPR_curve.png" width="420" alt="Precision-recall curve on the test split">

### Tracking

BoT-SORT with camera-motion compensation, detector confidence 0.1.

| Video | Frames | Drone found | Track IDs |
|---|---|---|---|
| `drone.mp4` | 7,201 | 97.6% | 34 |
| `drone_short_1.mp4` | 320 | 98.1% | 1 |
| `drone_short_2.mp4` | 314 | 100% | 1 |
| `drone_short_3.mp4` | 300 | 81.7% | 4 |

On `drone.mp4`, stock ByteTrack found the drone in 95.6% of frames with 44 IDs. Tuned ByteTrack
reached 97.5% with 36 IDs.

### Forecasting

Mean / median error in pixels on 640 px wide frames, measured on videos held out from tuning.

| Method | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|
| Assume no motion | 15.5 / 10.1 | 27.6 / 18.2 | 49.2 / 31.7 |
| **Constant velocity** | **6.9 / 3.5** | **14.9 / 7.9** | **38.5 / 23.1** |
| Constant acceleration | 8.0 / 4.2 | 19.0 / 11.6 | 59.6 / 40.4 |

All rows use camera-motion compensation. Constant acceleration loses because acceleration estimated
from a few noisy pixels grows quadratically when extrapolated. The drawn 90% region covered 84–86% of
outcomes on held-out video, so it is slightly overconfident.

The "ground truth" is the detector's own later output, so these numbers measure how well the motion is
forecast, not how accurately the drone is located. Full write-ups are in
[`results/results_20k.md`](results/results_20k.md) and
[`results/results_prediction.md`](results/results_prediction.md).

## Hardware

The robot is designed but not built yet. Each sheet is a standalone HTML page in [`docs/`](docs/).
Download the file and open it in a browser to read it.

<table>
<tr>
<td width="50%"><img src="docs/media/gimbal_design.png" alt="CVR-001 gimbal, front and side views with dimensions"></td>
<td width="50%"><img src="docs/media/water_module.png" alt="CVR-002 water module, side elevation on its tripod"></td>
</tr>
<tr>
<td><b><a href="docs/gimbal_design.html">CVR-001 tracking gimbal</a></b><br>
Two-axis mount: pan ±150°, tilt −10° to +80°. IMX477 camera behind a 16 mm lens (22° view), two
XL430 servos and a Jetson. About 85 ms from photons to motion, which is the delay the forecast
looks ahead to cover.</td>
<td><b><a href="docs/water_module.html">CVR-002 water module</a></b><br>
A 6.9 bar jet beside the camera, reaching an estimated 8–10 m from a 10 L tank. The robot aims on
its own. Water flows only while the operator holds the button, the arm key is on and the software
agrees, and any one of them stops it.</td>
</tr>
</table>

<img src="docs/media/robot3d.png" alt="3D model of the robot on its tripod tracking a drone">

[`docs/robot3d.html`](docs/robot3d.html) is an interactive Three.js model of both modules, with an
Arabic interface. Drag to orbit, let it follow the simulated drone, and hold the button to see the spray.

## Project layout

```
common.py     Shared defaults, path resolution, and input validation
configs/      Tracker settings (BoT-SORT, ByteTrack)
examples/     Standalone examples (segmentation demo)
tests/        Unit tests (pytest, no GPU or PyTorch needed)
docs/         Hardware drawings and the 3D model
fonts/        B612, the cockpit typeface used on the tracking display
results/      Rendered videos, pointing CSVs, evaluation tables
runs/drone/   Training curves, test plots and best.pt weights
videos/       Sample input clips
```

The dataset (18 GB) and the base COCO weights are not in the repo. Ultralytics downloads the weights
when needed. For training, put the Seraphim zips in `datasets/seraphim/zips/` and run
`prepare_dataset.py`. It also works on a partial download.

## Roadmap

- Build CVR-001 and run the forecast in pan/tilt angles from the servo encoders
- Export the detector to TensorRT and run it live on the Jetson
- Train on the full Seraphim set, with birds and aircraft as hard negatives
- Try an interacting-multiple-model filter to cut the 1-second error
- Estimate range from the drone's apparent size

## License

No license has been chosen for this fork yet — that is an owner decision still to be made.
Note that Ultralytics (below) is AGPL-3.0, which constrains how derivative work can be
distributed, and the Seraphim dataset has its own terms. Check both before any official or
commercial use.

## Credits

- Detection and tracking: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
  licensed under AGPL-3.0
- Training data: the Seraphim drone dataset
- Display typeface: [B612](https://b612-font.com/) by Airbus, under the SIL Open Font License
  ([`fonts/OFL.txt`](fonts/OFL.txt))
