# Drone motion prediction (image space, 1 s horizon)

Tracks (target centre to 0.01 px): detector + distance-tracker output of `runs/drone/drone_yolo26s_20k/weights/best.pt`
(`results/<video>_hud_pointing.csv`). Ground truth = the detector's own later detections,
so errors measure forecasting of the track, not absolute localisation.
Camera motion: sparse optical flow + RANSAC similarity transform between frames.
Tuning: process noise q grid-searched on drone_short_1 + drone_short_2 (mean error at 0.5 s).
Evaluation: drone.mp4 + drone_short_3.mp4 only (held out). Full table: `results/prediction_eval.csv`.

## Forecast error on held-out videos (pixels, 640 px wide frames; mean / median)

| Method | Camera comp. | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|---|
| Hold (no motion) | no | 15.7 / 11.6 | 28.3 / 21.0 | 51.5 / 39.9 |
| Hold (no motion) | yes | 15.3 / 11.3 | 27.4 / 20.5 | 49.9 / 39.1 |
| Kalman constant velocity, q=1.0 | no | 6.0 / 3.6 | 14.4 / 8.7 | 40.7 / 28.0 |
| **Kalman constant velocity, q=1.0** | **yes** | **5.9 / 3.5** | **14.1 / 8.6** | **39.8 / 27.5** |
| Kalman constant acceleration, q=0.1 | no | 6.6 / 3.9 | 17.8 / 10.5 | 64.9 / 39.6 |
| Kalman constant acceleration, q=0.1 | yes | 6.5 / 3.9 | 17.5 / 10.4 | 63.8 / 39.0 |

Findings
- Constant velocity halves the error of the no-motion baseline at 0.25–0.5 s; at 1 s the gain shrinks (−20% mean).
- Constant acceleration is worse than constant velocity at every horizon: acceleration estimated from
  noisy few-pixel detections is amplified quadratically when extrapolated.
- Camera compensation helps only slightly here because the cameras are nearly static
  (median shift 0.01–0.21 px/frame). It matters on a moving pan/tilt mount.

## Uncertainty calibration

The raw Kalman covariance is very conservative: the 2-sigma region contained 99–100% of outcomes.
A scale of 0.62 sigma, calibrated on the tuning clips for 90% coverage at 1 s, covered
85% (0.5 s) and 83% (1.0 s) on the held-out videos — slightly overconfident.
