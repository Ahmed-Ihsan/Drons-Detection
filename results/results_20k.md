# Drone detection — first training run (20k images)

Model: YOLO26s fine-tuned from COCO weights (`models/yolo26s.pt`)
Data: Seraphim drone dataset, train batch 3 only — 19,000 train / 1,000 val images
Training: 50 epochs, imgsz 640, batch 16, seed 0, RTX 4060 Laptop — 3.17 h
Weights: `runs/drone/drone_yolo26s_20k/weights/best.pt`

## Official test split (8,348 images, 8,625 drones)

| Metric | Value |
|---|---|
| mAP50 | 0.921 |
| mAP50-95 | 0.655 |
| Precision | 0.952 |
| Recall | 0.880 |
| Inference | 5.5 ms/image |

Validation (1,000 images): mAP50 0.964, mAP50-95 0.715

## Video tracking (BoT-SORT + GMC, track_buffer 150, conf 0.1)

| Video | Frames | Drone detected | Track IDs |
|---|---|---|---|
| drone.mp4 | 7,201 | 97.6% | 34 |
| drone_short_1.mp4 | 320 | 98.1% | 1 |
| drone_short_2.mp4 | 314 | 100% | 1 |
| drone_short_3.mp4 | 300 | 81.7% | 4 |

Tracker comparison on drone.mp4: ByteTrack default 95.6% / 44 IDs; ByteTrack tuned 97.5% / 36 IDs; BoT-SORT tuned 97.6% / 34 IDs.

## Baseline: stock COCO YOLO26s (no drone class) on drone.mp4

Detections in 81.1% of frames, labelled airplane 4895, kite 781, bird 357, cow 344 — never "drone".
