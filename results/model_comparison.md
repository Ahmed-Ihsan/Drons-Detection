# Drone model comparison: original vs hard-negative retrain

Generated 2026-12-22 16:30 +03 on NVIDIA GeForce RTX 4090. Same videos, same conf=0.05 pass, rates derived per threshold (Stage 1 method).

Retrain: clean YOLO26s, 50 epochs, imgsz 640, batch 64, 19,000 Seraphim drone images + 3,000 COCO val2017 hard negatives (person/bicycle/car/motorcycle/bus/truck/bird/airplane/kite/traffic light, empty labels), 1,000 val, official 8,349-image test split.
Test: mAP50=0.9108, mAP50-95=0.6351, P=0.9492, R=0.8807 (original README: mAP50=0.921).
The two no-drone street videos were deliberately held out of training for this measurement.

## False positives/minute (no-drone videos, lower is better)

| video | model | @0.1 | @0.25 | @0.4 | max conf |
|---|---|---|---|---|---|
| person-bicycle-car.mp4 | old | 309.37 | 155.8 | 92.36 | 0.912 |
| person-bicycle-car.mp4 | new | 27.82 | 14.47 | 5.56 | 0.631 |
| street-traffic.mp4 | old | 248.87 | 109.97 | 52.09 | 0.561 |
| street-traffic.mp4 | new | 248.87 | 104.18 | 40.51 | 0.593 |

## Drone-video coverage % (higher is better)

| video | model | @0.1 | @0.25 |
|---|---|---|---|
| drone_short_1.mp4 | old | 98.12 | 93.12 |
| drone_short_1.mp4 | new | 100.0 | 98.75 |
| drone_short_2.mp4 | old | 100.0 | 100.0 |
| drone_short_2.mp4 | new | 100.0 | 100.0 |
| drone_short_3.mp4 | old | 100.0 | 94.33 |
| drone_short_3.mp4 | new | 97.67 | 96.0 |

Read together: the retrain only wins if FP/min falls a lot while drone coverage stays close to the original model's. Coverage here is detection presence, not tracking identity; no human ground truth exists for these videos.

Open question: street-traffic FP/min at conf 0.1 is unchanged, so something in that scene still triggers many low-confidence detections; inspecting those detection frames is the next diagnostic step.
