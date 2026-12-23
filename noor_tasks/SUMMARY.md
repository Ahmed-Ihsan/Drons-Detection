# Summary of issues #2 to #6

Branch `noor-all-tasks`, started from `main` at `16aade6`. Nothing was pushed, and no issue or pull request was touched.
`./noor_tasks/run_all.sh` redoes everything and rewrites this file from the results.

Machine: macOS 27.2.1, arm64, Python 3.12.16, PyTorch 2.14.1, detector on mps (Apple GPU)

## #4 Unit tests on every pull request

**Asked:** a workflow that runs `python -m unittest` on Python 3.12 for pull requests and pushes to `main`, installing only
numpy and opencv-python-headless at the versions in `requirements.txt`, and a README badge.

**Done:** `.github/workflows/tests.yml` and the badge. The versions are read from `requirements.txt`, so they cannot drift.

**Result:** locally, 63 tests, all pass. A test broken on purpose made the command fail, as the check needs.

**Open:** GitHub has not run it, because nothing was pushed. **PR #7 by dantebo3010 already proposes the same workflow and
badge.** The teacher should choose one of the two.

## #6 Live camera in `track_hud.py`

**Asked:** a camera number in `--source`, the real frame rate or `--fps`, CSV rows written one by one and kept when the user
stops, file names with date and time, frame rate and delay shown, tests, and a README example.

**Done:** all of these, in `live.py` and `track_hud.py`, plus `--seconds` and `--device`. It needs no display, and Ctrl+C or `q`
end it cleanly. Video files are processed as before, apart from the trail in #3.

**Result:** 30 seconds on the Mac camera:

```
451 frames, target tracked in 214 (47.5%)
measured 15.0 fps over 30.0 s, 47 ms on average from picture to aim
```

**Open:** the issue asks for 5 minutes with `python track_hud.py --source 0 --show`, stopped with `q`. That needs a person.

## #5 Pan/tilt simulator

**Asked:** hover, straight, circle and sudden-turn paths, a virtual 22.2° camera, noise and misses from `nots.md`, the mount's
limits, speed and delay, the real tracker classes, aiming error and time in view for two modes, and tests. Noor added a random
path, CSV files and plots.

**Done:** `noor_tasks/simulate_gimbal.py`, run with `python -m noor_tasks.simulate_gimbal`. The seed is fixed.

**Result:** 10 runs of 10 s per path. The plot is `noor_tasks/results/simulator.png`.

| Path | Aim at | RMS error | Median | 95% | Within 1° | In view |
|---|---|---|---|---|---|---|
| hover | current | 0.08° | 0.07° | 0.12° | 100.0% | 100.0% |
| hover | forecast | 0.03° | 0.03° | 0.05° | 100.0% | 100.0% |
| straight | current | 1.93° | 1.21° | 3.66° | 42.7% | 100.0% |
| straight | forecast | 0.37° | 0.17° | 0.84° | 97.9% | 100.0% |
| circle | current | 1.25° | 1.02° | 2.37° | 48.0% | 100.0% |
| circle | forecast | 0.27° | 0.18° | 0.54° | 100.0% | 100.0% |
| turn | current | 1.91° | 1.90° | 2.52° | 2.9% | 100.0% |
| turn | forecast | 0.38° | 0.28° | 0.69° | 99.5% | 100.0% |
| random | current | 0.83° | 0.67° | 1.50° | 77.9% | 100.0% |
| random | forecast | 0.32° | 0.22° | 0.60° | 99.6% | 100.0% |

During the sudden turn itself the forecast overshoots, and for about 0.2 s it is worse than aiming at the current position.

**Open:** the mount reaches full speed at once, the camera motion is known exactly, and no path is hard enough to lose the
drone. Expect larger errors on the real mount.

## #3 Demo videos and GIF

**Asked:** render the four clips again, watch them, make a new GIF of at most 2.3 MB from `drone_short_1_hud.mp4`, and remove
the item from `nots.md`. Noor also asked for the trail to restart at scene cuts, and for a list of the cuts.

**Done:** `cuts.py` finds the cuts, with the rule that already made the lists in `labels/`, and the trail restarts there.
The videos, the GIF and `nots.md` are updated.

**Result:** 

| Clip | Target tracked | On `main` before | Cut frames found | Cut frames in `labels/` |
|---|---|---|---|---|
| `drone` | 97.1% | 96.8% | 1470, 1523, 1830, 3339, 3987, 4643, 4953, 5281, 6206, 6303 | 1470, 1523, 1830, 3339, 3987, 4643, 4953, 5281, 6206, 6303 |
| `drone_short_1` | 97.8% | 97.5% | none | none |
| `drone_short_2` | 99.4% | 99.4% | none | none |
| `drone_short_3` | 94.3% | 94.3% | 31, 114 | 31, 114 |

`docs/media/hud_demo.gif` is 2.18 MB (limit 2.3 MB).

**What looks wrong in the videos.** Seen on still frames of a trial render on a Linux CPU (every 20th frame of the short clips,
every 300th of `drone.mp4`, and the frames around the cuts), not by watching all of them play:

- That render found the same 12 cuts as `labels/`: `drone.mp4` 1470, 1523, 1830, 3339, 3987, 4643, 4953, 5281, 6206, 6303, and
  `drone_short_3.mp4` 31, 114. The other two clips have none.
- At two cuts, `drone_short_3` frame 31 and `drone.mp4` frame 3987, the drone reappears close enough to keep its ID and its
  filter. The forecast then jumps far to one side for some frames (seen at frames 40-42 and 3995). Only the trail is
  restarted at cuts. Restarting the filter too would change the tracking scores, so that is left to the teacher.
- After a cut the display shows "Searching" at the old place for up to about 10 frames, and for 31 frames after 1470.
- `drone.mp4` frames 4769-4844: the drone is visible over the field, but the detector misses it and the track is lost.
- Near the bottom edge the drone and its reticle are partly hidden by the readout strip.
- No reticle on a wrong object was seen in those stills.

**Open:** watch the four videos once more on the Mac and add anything that looks wrong.

## #2 Review the labels

**Asked:** review all 668 frames from the start, score the trackers again, and publish the final numbers in the README and
`nots.md`. The earlier pass over 64 frames does not count.

**Done:** no label was changed by the tools. The review page now ignores the earlier pass. It starts with the frames named in the
issue, then those where the model and the label differ (`results/label_disagreement.json`). When all 668 are done, `run_all.sh`
scores the trackers and fills in both files.

Frame 1470 of `drone.mp4`: the label says "no drone", and the model finds none there either, so the two agree. But a small white
drone is visible above the field, near x 261, y 463. The reviewer's decision: drone at [252.1, 453.8, 272.2, 475.8].

**Result:** All 668 labels reviewed. Tracking scores from `results/tracking_eval.csv`:

| Tracker | On the drone | ID changes within a shot |
|---|---|---|
| distance | 97.2% | 2 |
| botsort_drone | 95.5% | 24 |
| bytetrack_drone | 95.5% | 25 |

The README's "before" row was removed: that old tracker code is gone, so it cannot be scored on the new labels.

A person went through all 668 labels, and one was changed (`drone.mp4`, frame 1470). These numbers were measured on a Mac. The same code gives 32.6% for `person-bicycle-car.mp4` on Linux, and 42.2% on the Mac on both its CPU and its GPU, so small differences between computers matter here.

**Open:** Nothing.

## Changes outside the issues

- `requirements.txt`: the CUDA packages and triton are now installed only on Linux. They have no macOS version, so the
  install failed on a Mac.
- `track_hud.py`: the display no longer needs FriBiDi, which a Mac does not have by default.
