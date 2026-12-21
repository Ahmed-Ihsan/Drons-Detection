"""Stage 1 baseline measurements for CVrobot (honest measurement).

One command reproduces every number in results/baseline_report.md:

    .venv/bin/python measure_baseline.py            # full run (CPU inference)
    .venv/bin/python measure_baseline.py --skip-inference   # CSV analysis only
    .venv/bin/python measure_baseline.py --benchmark-frames 30

Sections:
1. Existing results: summary metrics of results/*_hud_pointing.csv and pooled
   forecast errors from results/prediction_eval.csv. These CSVs are detector
   output (pseudo-ground-truth), not human annotation.
2. Forecast ellipse calibration (calibrate_forecast.py).
3. False positives/minute: trained detector on the two no-drone videos.
   Every detection there is a false positive by construction. One pass at
   conf=0.05 records all confidences; rates at higher thresholds are derived.
4. Tracker A/B + threshold sweep on the three SHORT drone videos only
   (no sweep on the 7,201-frame video; CPU budget). Includes BoT-SORT GMC
   on/off (double camera-motion compensation question). Identity switches are
   measured against the existing pointing CSV as pseudo-reference.
5. Per-stage latency on drone_short_1 (detect+track / camera motion / HUD
   render), CPU numbers for this machine only.

Raw per-run track CSVs and variant configs go to results/stage1_eval/
(gitignored, regenerable). The summary JSON defaults to
results/baseline_metrics.json.
"""

import argparse
import csv
import json
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from calibrate_forecast import report as calibration_report
from common import DEFAULT_MODEL, DEFAULT_TRACKER, PROJECT_ROOT
from evaluate_tracking import load_tracks, matched_id_switches, summary_metrics

HERE = PROJECT_ROOT
RESULTS = HERE / "results"
EVAL_DIR = RESULTS / "stage1_eval"
DRONE_VIDEOS = ["drone", "drone_short_1", "drone_short_2", "drone_short_3"]
SHORT_VIDEOS = ["drone_short_1", "drone_short_2", "drone_short_3"]
NO_DRONE_VIDEOS = ["person-bicycle-car", "street-traffic"]
FP_THRESHOLDS = [0.1, 0.25, 0.4]


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": frames, "width": w, "height": h,
            "duration_s": round(frames / fps, 2)}


def existing_results():
    out = {"pointing_csvs": {}, "prediction_eval_pooled": {}}
    for stem in DRONE_VIDEOS:
        rows = load_tracks(RESULTS / f"{stem}_hud_pointing.csv")
        meta = video_meta(HERE / "videos" / f"{stem}.mp4")
        out["pointing_csvs"][stem] = {"video": meta, **summary_metrics(rows, meta["frames"])}
    pooled = defaultdict(lambda: {"n": 0, "weighted_mean_sum": 0.0})
    with open(RESULTS / "prediction_eval.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = f"{r['method']}|cam_comp={r['camera_comp']}|h={r['horizon_s']}s"
            n = int(r["n"])
            pooled[key]["n"] += n
            pooled[key]["weighted_mean_sum"] += n * float(r["mean_px"])
    for key, v in sorted(pooled.items()):
        out["prediction_eval_pooled"][key] = {
            "n": v["n"], "mean_px_weighted": round(v["weighted_mean_sum"] / v["n"], 2),
            "note": "pooled from per-video means weighted by n; medians cannot be pooled "
                    "from the summary CSV and are not reported pooled"}
    return out


def _load_model():
    from ultralytics import YOLO
    return YOLO(str(DEFAULT_MODEL))


def run_tracking(video_path, conf, tracker_cfg, max_frames=None):
    """All detections per frame + per-frame wall times (decode+detect+track)."""
    model = _load_model()
    rows, times = [], []
    results = model.track(source=str(video_path), conf=conf, tracker=str(tracker_cfg),
                          persist=True, stream=True, verbose=False, device="cpu")
    it = iter(results)
    frame = 0
    while True:
        t0 = time.perf_counter()
        try:
            r = next(it)
        except StopIteration:
            break
        times.append(time.perf_counter() - t0)
        if len(r.boxes):
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
            for tid, c, (cx, cy, w, h) in zip(ids, r.boxes.conf.tolist(), r.boxes.xywh.tolist()):
                rows.append({"frame": frame, "id": int(tid), "cx": cx, "cy": cy,
                             "w": w, "h": h, "conf": c})
        frame += 1
        if max_frames and frame >= max_frames:
            break
    return rows, times, frame


def false_positives():
    out = {}
    for stem in NO_DRONE_VIDEOS:
        path = HERE / "videos" / f"{stem}.mp4"
        meta = video_meta(path)
        model = _load_model()
        confs, times, frames = [], [], 0
        results = model.predict(source=str(path), conf=0.05, stream=True,
                                verbose=False, device="cpu")
        it = iter(results)
        while True:
            t0 = time.perf_counter()
            try:
                r = next(it)
            except StopIteration:
                break
            times.append(time.perf_counter() - t0)
            confs.extend(r.boxes.conf.tolist())
            frames += 1
        minutes = frames / meta["fps"] / 60.0
        out[stem] = {
            "video": meta, "frames_processed": frames,
            "pass_conf": 0.05,
            "mean_ms_per_frame": round(1000 * statistics.mean(times), 1),
            "fp_per_minute": {str(t): round(sum(1 for c in confs if c >= t) / minutes, 2)
                              for t in FP_THRESHOLDS},
            "detections_at_threshold": {str(t): sum(1 for c in confs if c >= t)
                                        for t in FP_THRESHOLDS},
            "max_conf": round(max(confs), 3) if confs else None,
        }
    return out


def _variant_config(name, replacements):
    text = Path(DEFAULT_TRACKER).read_text()
    for old, new in replacements:
        assert old in text, f"{old!r} not in default tracker config"
        text = text.replace(old, new)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_DIR / f"tracker_{name}.yaml"
    path.write_text(text)
    return path


SWEEP_VARIANTS = [
    # name, conf, config replacements (empty = default config)
    ("default", 0.1, []),
    ("gmc_none", 0.1, [("gmc_method: sparseOptFlow", "gmc_method: none")]),
    ("conf_0.25", 0.25, []),
    ("conf_0.05", 0.05, []),
    ("new_track_0.25", 0.1, [("new_track_thresh: 0.4", "new_track_thresh: 0.25")]),
    ("match_0.7", 0.1, [("match_thresh: 0.8", "match_thresh: 0.7")]),
]


def sweep(variants=SWEEP_VARIANTS):
    out = {}
    refs = {s: load_tracks(RESULTS / f"{s}_hud_pointing.csv") for s in SHORT_VIDEOS}
    for name, conf, replacements in variants:
        cfg = _variant_config(name, replacements) if replacements else DEFAULT_TRACKER
        per_video, all_times = {}, []
        for stem in SHORT_VIDEOS:
            path = HERE / "videos" / f"{stem}.mp4"
            meta = video_meta(path)
            rows, times, frames = run_tracking(path, conf, cfg)
            all_times.extend(times)
            per_video[stem] = {
                **summary_metrics(rows, meta["frames"]),
                **matched_id_switches(rows, refs[stem]),
                "ref_frames": len(refs[stem]),
                "mean_ms_per_frame": round(1000 * statistics.mean(times), 1),
            }
            EVAL_DIR.mkdir(parents=True, exist_ok=True)
            with open(EVAL_DIR / f"sweep_{name}_{stem}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "track_id", "conf", "cx", "cy", "w", "h"])
                for r in rows:
                    w.writerow([r["frame"], r["id"], f"{r['conf']:.3f}",
                                f"{r['cx']:.1f}", f"{r['cy']:.1f}", f"{r['w']:.1f}", f"{r['h']:.1f}"])
        out[name] = {
            "conf": conf,
            "config_changes": [f"{a} -> {b}" for a, b in replacements] or ["default config"],
            "per_video": per_video,
            "totals": {
                "coverage_pct_mean": round(statistics.mean(
                    v["coverage_pct"] for v in per_video.values()), 2),
                "track_ids_total": sum(v["track_ids"] for v in per_video.values()),
                "matched_id_switches_total": sum(
                    v["matched_id_switches"] for v in per_video.values()),
                "matched_frames_total": sum(v["matched_frames"] for v in per_video.values()),
                "segments_total": sum(v["segments"] for v in per_video.values()),
                "mean_ms_per_frame": round(1000 * statistics.mean(all_times), 1),
            },
        }
        print(f"sweep {name}: {out[name]['totals']}")
    return out


def _pct(times_ms):
    a = np.array(times_ms)
    return {"mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "n": int(len(a))}


def latency(stem="drone_short_1"):
    """Per-stage timing on one short clip, this CPU only.

    Uses the real Stage 2 pipeline: model.track -> CameraMotion ->
    MultiTargetTracker.update -> Renderer.draw(hud_state). The middle
    bucket therefore includes per-track Kalman warp/predict/update.
    """
    from predict_motion import CameraMotion
    from track_hud import Renderer
    from tracking_state import MultiTargetTracker, detections_from_boxes

    path = HERE / "videos" / f"{stem}.mp4"
    meta = video_meta(path)
    model = _load_model()
    results = model.track(source=str(path), conf=0.1, tracker=str(DEFAULT_TRACKER),
                          persist=True, stream=True, verbose=False, device="cpu")
    cam = CameraMotion()
    tracker = MultiTargetTracker(fps=meta["fps"])
    renderer = None
    t_detect, t_cam, t_render = [], [], []
    it = iter(results)
    frame = 0
    while True:
        t0 = time.perf_counter()
        try:
            r = next(it)
        except StopIteration:
            break
        t_detect.append(1000 * (time.perf_counter() - t0))
        img = r.orig_img
        h, w = img.shape[:2]
        if renderer is None:
            renderer = Renderer(w, h, 2.0, 60.0, meta["fps"], "Drone tracking",
                                "YOLO26s detector, BoT-SORT tracker, Kalman forecast",
                                path.name, lead=1.0)
        t0 = time.perf_counter()
        A = cam(img)
        tracker.update(frame, detections_from_boxes(r.boxes), A, w, h, 60.0)
        t_cam.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        renderer.draw(img, tracker.hud_state(frame, 1.0))
        t_render.append(1000 * (time.perf_counter() - t0))
        frame += 1
    total = [a + b + c for a, b, c in zip(t_detect, t_cam, t_render)]
    return {
        "video": stem, "frames": frame, "hardware": "CPU only, this VM (4 cores, no GPU)",
        "detect_track_decode_ms": _pct(t_detect),
        "camera_motion_ms": _pct(t_cam),
        "hud_render_scale2_ms": _pct(t_render),
        "total_ms": _pct(total),
        "effective_fps_mean": round(1000.0 / statistics.mean(total), 2),
        "note": "detect time includes video decode (streaming iterator); "
                "camera_motion_ms includes MultiTargetTracker.update (per-track "
                "Kalman warp/predict/update + primary selection); render at "
                "default --scale 2.0; excludes ffmpeg re-encode and disk writes",
    }


def render_report(out):
    """Markdown baseline report from the metrics dict (same numbers as JSON)."""
    m = out["machine"]
    lines = [
        "# CVrobot baseline measurements (Stage 1)",
        "",
        f"Generated: {out['generated']} by `measure_baseline.py` (one command "
        "reproduces every number; raw values in `baseline_metrics.json`).",
        "",
        f"- Model: `{out['model']}`",
        f"- Machine: {m['platform']}, Python {m['python']}, {m['cpu_cores']} cores, "
        f"{m['gpu']}" + (f", torch {m['torch']}, ultralytics {m['ultralytics']}"
                         if "torch" in m else ""),
        "",
        f"> **Ground-truth warning.** {out['ground_truth_warning']}",
        "",
        "## Existing results (pointing CSVs, pseudo-GT)",
        "",
        "| video | frames | coverage | track IDs | identity transitions | segments | mean conf |",
        "|---|---|---|---|---|---|---|",
    ]
    for stem, v in out["existing_results"]["pointing_csvs"].items():
        lines.append(
            f"| {stem}.mp4 | {v['total_frames']} | {v['coverage_pct']}% | "
            f"{v['track_ids']} | {v['identity_transitions_single_target']} | "
            f"{v['segments']} | {v['mean_conf']} |")
    lines += [
        "",
        "Pooled forecast error (weighted mean of per-video means, px; medians "
        "cannot be pooled from the summary CSV):",
        "",
        "| method | cam comp | horizon | n | mean px |",
        "|---|---|---|---|---|",
    ]
    for key, v in out["existing_results"]["prediction_eval_pooled"].items():
        method, comp, horizon = key.split("|")
        lines.append(f"| {method} | {comp.split('=')[1]} | {horizon[2:]} | "
                     f"{v['n']} | {v['mean_px_weighted']} |")
    cal = out["ellipse_calibration"]
    lines += [
        "",
        "## Forecast ellipse calibration",
        "",
        f"Current sigma {cal['sigma_current']}; tuned on {cal['tune_videos']}, "
        f"held-out eval on {cal['eval_videos']}. Pseudo-GT with hindsight "
        "camera motion, so coverage is an upper bound on live coverage.",
        "",
        "| horizon | coverage (tune) | coverage (held-out) | sigma90 tuned | "
        "its held-out coverage | sigma90 oracle |",
        "|---|---|---|---|---|---|",
    ]
    for h, v in cal["horizons"].items():
        lines.append(
            f"| {h}s | {v['coverage_current_tune']:.1%} (n={v['tune_n']}) | "
            f"{v['coverage_current_eval']:.1%} (n={v['eval_n']}) | "
            f"{v['sigma90_tuned']} | {v['coverage_tuned_on_eval']:.1%} | "
            f"{v['sigma90_eval_oracle']} |")
    if "false_positives" in out:
        lines += [
            "",
            "## False positives per minute (no-drone videos, CPU)",
            "",
            "Assumption: these videos contain no drone (sample frames inspected: "
            "a person/bicycle/car in a car park, and road traffic), so every "
            "detection is a false positive. One pass at conf=0.05; rates at "
            "higher thresholds derived from recorded confidences.",
            "",
            "| video | duration | FP/min @0.1 | FP/min @0.25 | FP/min @0.4 | "
            "max conf | ms/frame |",
            "|---|---|---|---|---|---|---|",
        ]
        for stem, v in out["false_positives"].items():
            fp = v["fp_per_minute"]
            lines.append(
                f"| {stem}.mp4 | {v['video']['duration_s']}s "
                f"({v['frames_processed']} frames) | {fp['0.1']} | {fp['0.25']} | "
                f"{fp['0.4']} | {v['max_conf']} | {v['mean_ms_per_frame']} |")
    if "sweep_short_videos" in out:
        lines += [
            "",
            "## Tracker A/B + threshold sweep (short videos only, CPU)",
            "",
            "drone_short_1/2/3 only (934 frames per variant); no sweep on the "
            "7,201-frame video (CPU budget). Identity switches are matched "
            "against the existing pointing CSV as pseudo-reference. Coverage is "
            "frames with >=1 detection (all targets, not just primary).",
            "",
            "| variant | conf | changes | mean coverage | track IDs (total) | "
            "matched ID switches | segments | ms/frame |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, v in out["sweep_short_videos"].items():
            t = v["totals"]
            lines.append(
                f"| {name} | {v['conf']} | {'; '.join(v['config_changes'])} | "
                f"{t['coverage_pct_mean']}% | {t['track_ids_total']} | "
                f"{t['matched_id_switches_total']} | {t['segments_total']} | "
                f"{t['mean_ms_per_frame']} |")
        lines += ["", "Per-video detail is in `baseline_metrics.json`; raw "
                  "per-run track CSVs in `results/stage1_eval/` (gitignored)."]
    if "latency" in out:
        lat = out["latency"]
        lines += [
            "",
            "## Per-stage latency (CPU, this machine only)",
            "",
            f"{lat['video']}.mp4, {lat['frames']} frames, {lat['hardware']}. "
            f"{lat['note']}.",
            "",
            "| stage | mean ms | p50 ms | p95 ms |",
            "|---|---|---|---|",
        ]
        for label, key in [("decode+detect+track", "detect_track_decode_ms"),
                           ("camera motion + tracker update", "camera_motion_ms"),
                           ("HUD render (scale 2.0)", "hud_render_scale2_ms"),
                           ("total", "total_ms")]:
            v = lat[key]
            lines.append(f"| {label} | {v['mean']} | {v['p50']} | {v['p95']} |")
        lines += ["", f"Effective rate at mean total: {lat['effective_fps_mean']} fps "
                  "(CPU; not a Jetson/GPU figure)."]
    lines += [
        "",
        "## Limitations",
        "",
        "- No human-annotated ground truth: IDF1/HOTA tooling exists "
        "(`evaluate_tracking.py`) but cannot be claimed on these videos yet.",
        "- Few videos, one camera style; forecast coverage uses hindsight "
        "camera motion (upper bound).",
        "- CPU numbers from one VM; Jetson/GPU latency will differ.",
        "- No-drone assumption for FP/min rests on sample-frame inspection, "
        "not frame-by-frame annotation.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-inference", action="store_true",
                        help="only analyse existing CSVs + calibration (no torch needed)")
    parser.add_argument("--benchmark-frames", type=int,
                        help="time tracking on this many frames of drone_short_1 and exit")
    parser.add_argument("--out-json", default=str(RESULTS / "baseline_metrics.json"))
    parser.add_argument("--out-md", default=str(RESULTS / "baseline_report.md"))
    args = parser.parse_args(argv)

    if args.benchmark_frames:
        rows, times, frames = run_tracking(HERE / "videos" / "drone_short_1.mp4",
                                           0.1, DEFAULT_TRACKER,
                                           max_frames=args.benchmark_frames)
        # first frame includes model warmup; report both
        print(f"benchmark: {frames} frames, mean {1000 * statistics.mean(times):.1f} ms/frame, "
              f"excluding first {1000 * statistics.mean(times[1:]):.1f} ms/frame, "
              f"{len(rows)} detections")
        return

    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
        "machine": {"platform": platform.platform(), "python": platform.python_version(),
                    "cpu_cores": __import__("os").cpu_count(), "gpu": "none (CPU inference)"},
        "model": str(DEFAULT_MODEL.relative_to(HERE)),
        "ground_truth_warning": "No human-annotated ground truth exists in this repo. "
                                "Pointing CSVs are detector output (pseudo-GT); numbers "
                                "against them measure self-agreement, not accuracy.",
        "existing_results": existing_results(),
        "ellipse_calibration": calibration_report(),
    }
    if not args.skip_inference:
        import torch
        import ultralytics
        out["machine"]["torch"] = torch.__version__
        out["machine"]["ultralytics"] = ultralytics.__version__
        out["false_positives"] = false_positives()
        print("false positives done")
        out["sweep_short_videos"] = sweep()
        out["latency"] = latency()
        print("latency done")
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out_json}")
    Path(args.out_md).write_text(render_report(out))
    print(f"wrote {args.out_md}")
    return out


if __name__ == "__main__":
    main()
