# CVrobot

[![Tests](https://github.com/Ahmed-Ihsan/Drons-Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Ihsan/Drons-Detection/actions/workflows/tests.yml)

Finds a drone in a camera feed, keeps track of it, and predicts where it will be a second from now,
so a pan/tilt robot can aim at where the drone is going rather than where it was.

![Tracking display: the boresight at centre, the drone in an amber reticle, the white forecast line ending in a dashed 90% region, and pan/tilt readouts along the bottom](docs/media/hud_demo.gif)

*Real output of `track_hud.py` on `drone_short_1.mp4`. Amber is what the camera measured, white is the
1-second forecast, and the dashed circle is where the drone should be 9 times out of 10.*

| Detection, test split | Tracking, long video | Forecast error, 0.5 s ahead |
|---|---|---|
| **0.921** mAP50 on 8,348 images | On the drone in **97.0%** of 668 labelled frames (draft labels)<!-- on-drone --> | **8.6 px** median, under half the no-motion baseline |

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[YOLO26s<br/>drone detector]
    B --> C[Distance<br/>tracker]
    C --> D[Kalman filter<br/>constant velocity]
    E[Camera motion<br/>optical flow + RANSAC] --> D
    D --> F[Tracking display<br/>and pointing CSV]
    D -.planned.-> G[Pan/tilt gimbal<br/>CVR-001]
```

1. **Detect.** YOLO26s is retrained on the Seraphim drone dataset. The stock COCO model never says
   "drone": on the same video it reports airplanes, kites, birds and cows.
2. **Track.** Each detection is matched by its distance from where a Kalman filter expects the drone.
   Trackers that match by box overlap lose a 10 px drone as soon as it moves its own width in a frame.
3. **Forecast.** A constant-velocity Kalman filter predicts the drone's position. Camera shake is removed
   first, so the filter sees the drone's motion and not the camera's.
4. **Point.** Each frame gets a pan and tilt error in degrees, written to CSV and drawn on the display.
   On the gimbal those angles become servo commands.

## Quick start

Python 3.12 and an NVIDIA GPU are recommended. The trained weights are in the repo, so tracking works
without training anything.

```bash
git clone https://github.com/Ahmed-Ihsan/Drons-Detection.git
cd Drons-Detection
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

Render the tracking display for a video (written to `results/<name>_hud.mp4`):

```bash
python track_hud.py --source videos/drone_short_1.mp4
```

Point it at your own footage and tell it the camera's field of view so the angles come out right:

```bash
python track_hud.py --source my_clip.mp4 --hfov 22.2 --lead 0.5 --show
```

Use a live camera by giving its number instead of a file. It needs no display; add `--show` for a window:

```bash
python track_hud.py --source 0 --show            # stop with q or Ctrl+C
python track_hud.py --source 0 --no-video --seconds 30 --device mps    # Apple Silicon, CSV only
```

The frame rate and the delay per frame are measured and printed while it runs. Each run is saved under its own
date and time, `results/live_<date>_<time>_hud.mp4` and `_hud_pointing.csv`, however it is stopped.

## Scripts

| Script | What it does | Writes |
|---|---|---|
| [`track_hud.py`](track_hud.py) | Detects, tracks and forecasts, then draws the tracking display | `results/<name>_hud.mp4`, `_hud_pointing.csv` |
| [`label_videos.py`](label_videos.py) | `draft` suggests drone positions on the sample clips, `compare` finds where the detector disagrees with them, `review` opens a page to correct them | `labels/<name>.json` |
| [`evaluate_tracking.py`](evaluate_tracking.py) | Scores trackers against the labels, and counts false alarms on drone-free clips | `results/tracking_eval.csv` |
| [`track_drone.py`](track_drone.py) | Plain Ultralytics tracking with standard boxes, kept as the baseline | `runs/track/drone/`, `<name>_tracks.csv` |
| [`predict_motion.py`](predict_motion.py) | Tunes the forecast on two clips and scores it on two others | `results/prediction_eval.csv` |
| [`noor_tasks/simulate_gimbal.py`](noor_tasks/simulate_gimbal.py) | Tests aiming on a simulated pan/tilt mount | `noor_tasks/results/simulator*` |
| [`train_drone.py`](train_drone.py) | Retrains YOLO26s on the drone dataset; `--resume` continues a run | `runs/drone/<name>/` |
| [`prepare_dataset.py`](prepare_dataset.py) | Unpacks the dataset zips and builds the train, val and test lists | `datasets/seraphim/seraphim.yaml` |
| [`segment_video.py`](segment_video.py) | General YOLO instance segmentation on any video | `runs/segment/` |

Useful options for `track_hud.py`:

| Option | Default | Meaning |
|---|---|---|
| `--hfov` | `60` | Camera horizontal field of view in degrees, used to turn pixels into angles |
| `--lead` | `1.0` | How far ahead the forecast is drawn, in seconds. `0` turns it off |
| `--trail` | `45` | Length of the measured trail, in frames |
| `--q` | `1.0` | Kalman process noise, as tuned by `predict_motion.py` |
| `--tracker` | `distance` | The distance tracker, or an Ultralytics YAML such as `configs/botsort_drone.yaml` |
| `--fps` | measured | Frame rate, if the file's or the measured one is wrong |
| `--seconds` | off | Stop a camera after this long |
| `--device` | automatic | Where the detector runs, such as `cpu`, `0` or `mps` |
| `--no-video` | off | Write only the pointing CSV, which is much faster |
| `--scale` | `2.0` | Output resolution as a multiple of the source |
| `--show` | off | Show frames live while rendering. Press `q` to stop |

The pointing CSV has one row per frame: `frame, track_id, conf, cx, cy, pan_deg, tilt_deg`.

## Results

### Detection

YOLO26s fine-tuned from COCO weights on 19,000 Seraphim images for 50 epochs (3.2 hours on an
RTX 4060 Laptop GPU). Scored on the official test split of 8,348 images containing 8,625 drones.

| mAP50 | mAP50-95 | Precision | Recall | Speed |
|---|---|---|---|---|
| 0.921 | 0.655 | 0.952 | 0.880 | 5.5 ms per image |

<img src="runs/drone/drone_yolo26s_20k_test/BoxPR_curve.png" width="420" alt="Precision-recall curve on the test split">

### Tracking

<!-- tracking:start -->
Scored on 668 labelled frames from four clips, detector confidence 0.1. "On the drone" means the followed
target is within one drone size (at least 10 px) of the label.

| Tracker | On the drone | Same, `drone_short_3.mp4` | ID changes within a shot |
|---|---|---|---|
| Before: BoT-SORT, old target logic | 96.1% | 80.0% | 57 |
| BoT-SORT, new target logic | 95.4% | 78.3% | 25 |
| ByteTrack, new target logic | 95.4% | 78.3% | 27 |
| **Distance tracker, new target logic** | **97.0%** | **95.0%** | **3** |

**The labels are drafts.** They come from the same detector at a higher resolution, with four frames
corrected by hand, and their review is not finished. Run `python label_videos.py review`, then
`python evaluate_tracking.py`, to get final numbers.

False alarms are the main weakness. On two clips with no drone, a target is still followed in 8.0%
(`street-traffic.mp4`) and 32.6% (`person-bicycle-car.mp4`) of frames, because every training image
contains a drone. The tracker cannot fix that; negative training images can.
<!-- tracking:end -->

### Forecasting

Mean / median error in pixels on 640 px wide frames, measured on videos held out from tuning.

| Method | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|
| Assume no motion | 15.3 / 11.3 | 27.4 / 20.5 | 49.9 / 39.1 |
| **Constant velocity** | **5.9 / 3.5** | **14.1 / 8.6** | **39.8 / 27.5** |
| Constant acceleration | 6.5 / 3.9 | 17.5 / 10.4 | 63.8 / 39.0 |

All rows use camera-motion compensation. Constant acceleration loses because acceleration estimated
from a few noisy pixels grows quadratically when extrapolated. The drawn 90% region covered 83–85% of
outcomes on held-out video, so it is slightly overconfident.

The "ground truth" is the detector's own later output, so these numbers measure how well the motion is
forecast, not how accurately the drone is located. Full write-ups are in
[`results/results_20k.md`](results/results_20k.md) and
[`results/results_prediction.md`](results/results_prediction.md).

### Aiming, in simulation

`python -m noor_tasks.simulate_gimbal` flies a virtual drone past a virtual CVR-001 mount (22.2° camera, 85 ms
delay, 340°/s) and lets the real tracker aim it. RMS aiming error, 10 runs per path:

| Aim at | Hover | Straight, 20 m/s at 30 m | Circle | Sudden turn | Random |
|---|---|---|---|---|---|
| Current position | 0.08° | 1.93° | 1.25° | 1.91° | 0.83° |
| **Forecast** | **0.03°** | **0.37°** | **0.27°** | **0.38°** | **0.32°** |

The drone stayed in the picture in every run. During the sudden turn itself the forecast overshoots for a moment.
The simulated mount reaches full speed at once and its camera motion is known exactly, so expect larger errors on
the real one. Table and plot: [`noor_tasks/results/`](noor_tasks/results/).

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
configs/      Tracker settings (BoT-SORT, ByteTrack)
docs/         Hardware drawings and the 3D model
fonts/        B612, the cockpit typeface used on the tracking display
labels/       Drone positions on the sample clips, for evaluation
results/      Rendered videos, pointing CSVs, evaluation tables
noor_tasks/   Gimbal simulator, and run_all.sh to redo every result on a Mac
tests/        Unit tests: python -m unittest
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

## Credits

- Detection and tracking: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
  licensed under AGPL-3.0
- Training data: the Seraphim drone dataset
- Display typeface: [B612](https://b612-font.com/) by Airbus, under the SIL Open Font License
  ([`fonts/OFL.txt`](fonts/OFL.txt))
