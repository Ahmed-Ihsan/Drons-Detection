# CVrobot baseline measurements (Stage 1)

Generated: 2026-12-21 17:17 UTC by `measure_baseline.py` (one command reproduces every number; raw values in `baseline_metrics.json`).

- Model: `runs/drone/drone_yolo26s_20k/weights/best.pt`
- Machine: Linux-7.0.0-58-generic-x86_64-with-glibc2.39, Python 3.12.3, 4 cores, none (CPU inference), torch 2.16.0+cpu, ultralytics 8.4.251

> **Ground-truth warning.** No human-annotated ground truth exists in this repo. Pointing CSVs are detector output (pseudo-GT); numbers against them measure self-agreement, not accuracy.

## Existing results (pointing CSVs, pseudo-GT)

| video | frames | coverage | track IDs | identity transitions | segments | mean conf |
|---|---|---|---|---|---|---|
| drone.mp4 | 7201 | 97.57% | 35 | 59 | 86 | 0.6007 |
| drone_short_1.mp4 | 320 | 98.12% | 2 | 6 | 9 | 0.5982 |
| drone_short_2.mp4 | 314 | 100.0% | 1 | 0 | 1 | 0.6114 |
| drone_short_3.mp4 | 300 | 81.67% | 5 | 4 | 6 | 0.5375 |

Pooled forecast error (weighted mean of per-video means, px; medians cannot be pooled from the summary CSV):

| method | cam comp | horizon | n | mean px |
|---|---|---|---|---|
| Kalman CA q=0.1 | no | 0.25s | 6767 | 8.11 |
| Kalman CA q=0.1 | no | 0.5s | 6534 | 19.23 |
| Kalman CA q=0.1 | no | 1.0s | 6090 | 60.77 |
| Kalman CA q=0.1 | yes | 0.25s | 6767 | 8.02 |
| Kalman CA q=0.1 | yes | 0.5s | 6534 | 18.95 |
| Kalman CA q=0.1 | yes | 1.0s | 6090 | 59.58 |
| Kalman CV q=1.0 | no | 0.25s | 6767 | 6.96 |
| Kalman CV q=1.0 | no | 0.5s | 6534 | 15.15 |
| Kalman CV q=1.0 | no | 1.0s | 6090 | 39.42 |
| Kalman CV q=1.0 | yes | 0.25s | 6767 | 6.86 |
| Kalman CV q=1.0 | yes | 0.5s | 6534 | 14.85 |
| Kalman CV q=1.0 | yes | 1.0s | 6090 | 38.47 |
| hold (no motion) | no | 0.25s | 6767 | 15.97 |
| hold (no motion) | no | 0.5s | 6534 | 28.44 |
| hold (no motion) | no | 1.0s | 6090 | 50.8 |
| hold (no motion) | yes | 0.25s | 6767 | 15.49 |
| hold (no motion) | yes | 0.5s | 6534 | 27.56 |
| hold (no motion) | yes | 1.0s | 6090 | 49.21 |

## Forecast ellipse calibration

Current sigma 0.62; tuned on ['drone_short_1', 'drone_short_2'], held-out eval on ['drone', 'drone_short_3']. Pseudo-GT with hindsight camera motion, so coverage is an upper bound on live coverage.

| horizon | coverage (tune) | coverage (held-out) | sigma90 tuned | its held-out coverage | sigma90 oracle |
|---|---|---|---|---|---|
| 0.25s | 95.7% (n=587) | 89.3% (n=6767) | 0.5275 | 85.5% | 0.6439 |
| 0.5s | 93.7% (n=572) | 86.4% (n=6534) | 0.5524 | 83.3% | 0.7352 |
| 1.0s | 90.9% (n=548) | 84.1% (n=6090) | 0.6072 | 83.7% | 0.8251 |

## False positives per minute (no-drone videos, CPU)

Assumption: these videos contain no drone (sample frames inspected: a person/bicycle/car in a car park, and road traffic), so every detection is a false positive. One pass at conf=0.05; rates at higher thresholds derived from recorded confidences.

| video | duration | FP/min @0.1 | FP/min @0.25 | FP/min @0.4 | max conf | ms/frame |
|---|---|---|---|---|---|---|
| person-bicycle-car.mp4 | 53.92s (647 frames) | 309.37 | 155.8 | 92.36 | 0.912 | 106.0 |
| street-traffic.mp4 | 10.37s (311 frames) | 248.87 | 109.97 | 52.09 | 0.561 | 120.2 |

## Tracker A/B + threshold sweep (short videos only, CPU)

drone_short_1/2/3 only (934 frames per variant); no sweep on the 7,201-frame video (CPU budget). Identity switches are matched against the existing pointing CSV as pseudo-reference. Coverage is frames with >=1 detection (all targets, not just primary).

| variant | conf | changes | mean coverage | track IDs (total) | matched ID switches | segments | ms/frame |
|---|---|---|---|---|---|---|---|
| default | 0.1 | default config | 93.26% | 7 | 9 | 15 | 148.9 |
| gmc_none | 0.1 | gmc_method: sparseOptFlow -> gmc_method: none | 93.26% | 7 | 9 | 15 | 134.6 |
| conf_0.25 | 0.25 | default config | 89.5% | 8 | 9 | 25 | 149.0 |
| conf_0.05 | 0.05 | default config | 93.79% | 7 | 7 | 11 | 143.0 |
| new_track_0.25 | 0.1 | new_track_thresh: 0.4 -> new_track_thresh: 0.25 | 91.73% | 7 | 7 | 14 | 143.1 |
| match_0.7 | 0.1 | match_thresh: 0.8 -> match_thresh: 0.7 | 91.63% | 13 | 24 | 36 | 136.8 |

Per-video detail is in `baseline_metrics.json`; raw per-run track CSVs in `results/stage1_eval/` (gitignored).

## Per-stage latency (CPU, this machine only)

drone_short_1.mp4, 320 frames, CPU only, this VM (4 cores, no GPU). detect time includes video decode (streaming iterator); camera_motion_ms includes MultiTargetTracker.update (per-track Kalman warp/predict/update + primary selection); render at default --scale 2.0; excludes ffmpeg re-encode and disk writes.

| stage | mean ms | p50 ms | p95 ms |
|---|---|---|---|
| decode+detect+track | 135.54 | 133.27 | 191.33 |
| camera motion + tracker update | 2.8 | 1.74 | 2.42 |
| HUD render (scale 2.0) | 35.49 | 23.74 | 76.75 |
| total | 173.84 | 176.77 | 255.91 |

Effective rate at mean total: 5.75 fps (CPU; not a Jetson/GPU figure).

## Limitations

- No human-annotated ground truth: IDF1/HOTA tooling exists (`evaluate_tracking.py`) but cannot be claimed on these videos yet.
- Few videos, one camera style; forecast coverage uses hindsight camera motion (upper bound).
- CPU numbers from one VM; Jetson/GPU latency will differ.
- No-drone assumption for FP/min rests on sample-frame inspection, not frame-by-frame annotation.

## Stage 2 real-video validation (track_hud.py, real model, CPU)

End-to-end runs of the multi-target HUD (outputs in `results/stage1_eval/`,
gitignored: `short{1,3}_check_hud.mp4`, `*_hud_pointing.csv`, `*_hud_tracks.csv`):

| video | all-target coverage | primary coverage | track IDs | primary ID transitions | re-links |
|---|---|---|---|---|---|
| drone_short_1 (320f) | 98.12% (= old) | 96.25% (old pointing 98.12%) | 2 (= old) | 0 (old 6) | 0 |
| drone_short_3 (300f) | 81.67% (= old) | 70.67% (old pointing 81.67%) | 4 (old 5) | 2 (old 4) | 1 |

Reading: detection coverage is unchanged; the primary pointing row is emptier
because unconfirmed detections (track id -1: 6 frames in short_1, 28 in
short_3) no longer count as the target, and the primary is held through its
1 s grace instead of instantly switching. In exchange identity stability
improves (0 and 2 primary transitions vs 6 and 4). Whether that trade is
right for pointing is a product decision, now measured.

## Conclusions

- **False positives are the dominant problem.** On no-drone footage the
  detector fires 309/min (person-bicycle-car) and 249/min (street-traffic) at
  conf 0.1, still 92/min and 52/min at conf 0.4, with max confidence 0.91 on
  a person. Raising the threshold cannot fix this; hard-negative training
  (people, cars, birds) is the lever (Stage 5).
- **GMC on/off made no measured difference** on the three short videos
  (identical coverage, IDs, switches, segments) and off was ~10% faster
  (134.6 vs 148.9 ms/frame). Default left unchanged: three short clips are
  not enough evidence to disable camera-motion compensation for the tracker
  on longer, shakier footage.
- **conf 0.05** slightly improved short-video coverage/switches/segments vs
  0.1, but would worsen the already-large FP rate; default stays 0.1.
- **match_thresh 0.7 is clearly worse** (13 IDs, 24 switches vs 7/9).
  new_track_thresh 0.25 traded coverage for fewer switches.
- **Latency (CPU):** 173.8 ms/frame mean total (5.75 fps); detection is
  135.5 ms of it, HUD render 35.5 ms at scale 2.0. Real-time needs GPU/Jetson
  or a smaller model/input (Stage 6).
