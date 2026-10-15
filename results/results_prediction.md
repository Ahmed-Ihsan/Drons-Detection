# Drone motion prediction (image space, 1 s horizon)

Tracks (target centre rounded to the nearest pixel): detector + BoT-SORT output of `runs/drone/drone_yolo26s_20k/weights/best.pt`
(`results/<video>_hud_pointing.csv`). Ground truth = the detector's own later detections,
so errors measure forecasting of the track, not absolute localisation.
Camera motion: sparse optical flow + RANSAC similarity transform between frames.
Tuning: process noise q grid-searched on drone_short_1 + drone_short_2 (mean error at 0.5 s).
Evaluation: drone.mp4 + drone_short_3.mp4 only (held out). Full table: `results/prediction_eval.csv`.

## Forecast error on held-out videos (pixels, 640 px wide frames; mean / median)

| Method | Camera comp. | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|---|
| Hold (no motion) | no | 16.0 / 10.3 | 28.4 / 18.7 | 50.8 / 32.5 |
| Hold (no motion) | yes | 15.5 / 10.1 | 27.6 / 18.2 | 49.2 / 31.7 |
| Kalman constant velocity, q=1.0 | no | 7.0 / 3.5 | 15.1 / 8.0 | 39.4 / 23.7 |
| **Kalman constant velocity, q=1.0** | **yes** | **6.9 / 3.5** | **14.9 / 7.9** | **38.5 / 23.1** |
| Kalman constant acceleration, q=0.1 | no | 8.1 / 4.2 | 19.2 / 11.8 | 60.8 / 40.9 |
| Kalman constant acceleration, q=0.1 | yes | 8.0 / 4.2 | 19.0 / 11.6 | 59.6 / 40.4 |

Findings
- Constant velocity halves the error of the no-motion baseline at 0.25–0.5 s; at 1 s the gain shrinks (−24% mean).
- Constant acceleration is worse than constant velocity at every horizon: acceleration estimated from
  noisy few-pixel detections is amplified quadratically when extrapolated.
- Camera compensation helps only slightly here because the cameras are nearly static
  (median shift 0.01–0.21 px/frame). It matters on a moving pan/tilt mount.

## Uncertainty calibration

The raw Kalman covariance is very conservative: the 2-sigma region contained 99–100% of outcomes.
A scale of 0.62 sigma, calibrated on the tuning clips for 90% coverage at 1 s, covered
86% (0.5 s) and 84% (1.0 s) on the held-out videos — slightly overconfident.
