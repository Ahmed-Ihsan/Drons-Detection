"""Honest tracking measurement: summary metrics, IDF1 and HOTA.

Track CSV format (used for both predictions and ground truth):

    frame,track_id,cx,cy,w,h,conf

- ``frame``: integer frame index (0-based). One row per detection; a frame
  may have several rows (several targets) or none. Rows with an empty
  ``track_id`` are ignored, so the ``*_hud_pointing.csv`` files written by
  track_hud.py can be read directly.
- ``cx,cy``: box centre in pixels. ``w,h``: box size in pixels (optional;
  required for HOTA and for IoU-based IDF1 matching).
- ``conf``: detector confidence (optional, ignored by the metrics).
- ``x1,y1,x2,y2`` columns are accepted instead of ``cx,cy,w,h``.

IMPORTANT — ground truth: this repository contains no manually annotated
ground truth. The existing ``results/*_hud_pointing.csv`` files are detector
output (pseudo-ground-truth). IDF1/HOTA computed against them measure
agreement with the detector's own earlier output, NOT accuracy against
reality. They become meaningful accuracy numbers only once a human-annotated
ground-truth CSV in the format above exists.

CLI:
    python evaluate_tracking.py results/drone_hud_pointing.csv
    python evaluate_tracking.py pred.csv --gt gt.csv --json out.json
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load_tracks(csv_path):
    """Read a track CSV into a list of dicts: frame, id, cx, cy, w, h, conf."""
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("track_id") in (None, ""):
                continue
            row = {"frame": int(r["frame"]), "id": int(r["track_id"])}
            if r.get("x1") not in (None, ""):
                x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                row.update(cx=(x1 + x2) / 2, cy=(y1 + y2) / 2, w=x2 - x1, h=y2 - y1)
            else:
                row.update(cx=float(r["cx"]), cy=float(r["cy"]),
                           w=float(r["w"]) if r.get("w") not in (None, "") else None,
                           h=float(r["h"]) if r.get("h") not in (None, "") else None)
            row["conf"] = float(r["conf"]) if r.get("conf") not in (None, "") else None
            rows.append(row)
    rows.sort(key=lambda r: (r["frame"], r["id"]))
    return rows


def summary_metrics(rows, total_frames=None):
    """Coverage / identity statistics that need no ground truth.

    ``identity_transitions`` counts id changes between consecutive detected
    frames in a single-target sequence (the pointing-CSV case). For
    multi-target CSVs use ``segments`` / ``segments_per_id`` instead:
    a segment is a maximal run of consecutive frames for one identity.
    """
    if total_frames is None:
        total_frames = max((r["frame"] for r in rows), default=-1) + 1
    by_frame = defaultdict(list)
    by_id = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r["id"])
        by_id[r["id"]].append(r["frame"])
    segments = 0
    for frames in by_id.values():
        frames.sort()
        segments += 1 + sum(1 for a, b in zip(frames, frames[1:]) if b > a + 1)
    lengths = [len(v) for v in by_id.values()]
    single = [ids[0] for _, ids in sorted(by_frame.items()) if len(ids) == 1]
    transitions = sum(1 for a, b in zip(single, single[1:]) if a != b)
    confs = [r["conf"] for r in rows if r["conf"] is not None]
    return {
        "total_frames": total_frames,
        "frames_with_detection": len(by_frame),
        "coverage_pct": round(100.0 * len(by_frame) / total_frames, 2) if total_frames else 0.0,
        "detections": len(rows),
        "track_ids": len(by_id),
        "identity_transitions_single_target": transitions,
        "segments": segments,
        "segments_per_id": round(segments / len(by_id), 3) if by_id else 0.0,
        "track_length_mean": round(statistics.mean(lengths), 2) if lengths else 0.0,
        "track_length_median": statistics.median(lengths) if lengths else 0,
        "track_length_max": max(lengths) if lengths else 0,
        "mean_conf": round(statistics.mean(confs), 4) if confs else None,
    }


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a["cx"] - a["w"] / 2, a["cy"] - a["h"] / 2, a["cx"] + a["w"] / 2, a["cy"] + a["h"] / 2
    bx1, by1, bx2, by2 = b["cx"] - b["w"] / 2, b["cy"] - b["h"] / 2, b["cx"] + b["w"] / 2, b["cy"] + b["h"] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def _has_boxes(rows):
    return bool(rows) and all(r["w"] is not None and r["h"] is not None for r in rows)


def _match_frame(gt_rows, pred_rows, iou_thresh=0.5, max_dist=30.0):
    """Greedy best-first matching within one frame. Returns [(gt, pred, score)]."""
    pairs = []
    use_iou = _has_boxes(gt_rows) and _has_boxes(pred_rows)
    for g in gt_rows:
        for p in pred_rows:
            if use_iou:
                score = _iou(g, p)
                if score >= iou_thresh:
                    pairs.append((score, g, p))
            else:
                dist = math.hypot(g["cx"] - p["cx"], g["cy"] - p["cy"])
                if dist <= max_dist:
                    pairs.append((-dist, g, p))
    pairs.sort(key=lambda t: -t[0])
    used_g, used_p, out = set(), set(), []
    for score, g, p in pairs:
        if id(g) in used_g or id(p) in used_p:
            continue
        used_g.add(id(g))
        used_p.add(id(p))
        out.append((g, p, score))
    return out


def _optimal_assignment(weight):
    """Max-weight bipartite matching for a dict {(i, j): w}. Returns total weight.

    Exact DP over subsets for up to 20 columns; greedy fallback beyond that
    (documented approximation, only relevant for very many identities).
    """
    rows = sorted({i for i, _ in weight})
    cols = sorted({j for _, j in weight})
    if not rows or not cols:
        return 0
    if len(cols) > 20:
        total, used_r, used_c = 0, set(), set()
        for (i, j), w in sorted(weight.items(), key=lambda kv: -kv[1]):
            if i not in used_r and j not in used_c:
                used_r.add(i)
                used_c.add(j)
                total += w
        return total
    col_index = {c: k for k, c in enumerate(cols)}
    dp = {0: 0}
    for i in rows:
        ndp = dict(dp)
        for mask, val in dp.items():
            for (ii, j), w in weight.items():
                if ii != i:
                    continue
                bit = 1 << col_index[j]
                if not mask & bit:
                    ndp[mask | bit] = max(ndp.get(mask | bit, 0), val + w)
        dp = ndp
    return max(dp.values())


def idf1(gt_rows, pred_rows, iou_thresh=0.5, max_dist=30.0):
    """IDF1 / IDP / IDR (Ristani et al.). Matching: IoU if boxes, else centre distance."""
    gt_by_frame, pred_by_frame = defaultdict(list), defaultdict(list)
    for r in gt_rows:
        gt_by_frame[r["frame"]].append(r)
    for r in pred_rows:
        pred_by_frame[r["frame"]].append(r)
    overlap = Counter()
    for frame, gts in gt_by_frame.items():
        for g, p, _ in _match_frame(gts, pred_by_frame.get(frame, []), iou_thresh, max_dist):
            overlap[(g["id"], p["id"])] += 1
    idtp = _optimal_assignment(dict(overlap))
    idfp = len(pred_rows) - idtp
    idfn = len(gt_rows) - idtp
    denom = 2 * idtp + idfp + idfn
    return {
        "idf1": round(2 * idtp / denom, 4) if denom else 0.0,
        "idp": round(idtp / (idtp + idfp), 4) if idtp + idfp else 0.0,
        "idr": round(idtp / (idtp + idfn), 4) if idtp + idfn else 0.0,
        "idtp": idtp, "idfp": idfp, "idfn": idfn,
        "matching": "iou>=%.2f" % iou_thresh if (_has_boxes(gt_rows) and _has_boxes(pred_rows))
                    else "centre_dist<=%.0fpx" % max_dist,
    }


def hota(gt_rows, pred_rows, alphas=None):
    """HOTA (Luiten et al.), averaged over IoU thresholds. Requires boxes."""
    if not (_has_boxes(gt_rows) and _has_boxes(pred_rows)):
        raise ValueError("HOTA needs box sizes (w,h) in both CSVs")
    if alphas is None:
        alphas = [round(0.05 * k, 2) for k in range(1, 20)]
    gt_by_frame, pred_by_frame = defaultdict(list), defaultdict(list)
    for r in gt_rows:
        gt_by_frame[r["frame"]].append(r)
    for r in pred_rows:
        pred_by_frame[r["frame"]].append(r)
    gt_counts = Counter(r["id"] for r in gt_rows)
    pred_counts = Counter(r["id"] for r in pred_rows)
    scores, det_as, ass_as = [], [], []
    for alpha in alphas:
        matches = []
        for frame, gts in gt_by_frame.items():
            matches.extend(_match_frame(gts, pred_by_frame.get(frame, []), iou_thresh=alpha))
        tp = len(matches)
        fn = len(gt_rows) - tp
        fp = len(pred_rows) - tp
        det_a = tp / (tp + fn + fp) if tp + fn + fp else 0.0
        pair_counts = Counter((g["id"], p["id"]) for g, p, _ in matches)
        if tp:
            ass_a = statistics.mean(
                pair_counts[(g["id"], p["id"])] /
                (gt_counts[g["id"]] + pred_counts[p["id"]] - pair_counts[(g["id"], p["id"])])
                for g, p, _ in matches)
        else:
            ass_a = 0.0
        det_as.append(det_a)
        ass_as.append(ass_a)
        scores.append(math.sqrt(det_a * ass_a))
    return {
        "hota": round(statistics.mean(scores), 4),
        "deta": round(statistics.mean(det_as), 4),
        "assa": round(statistics.mean(ass_as), 4),
        "alphas": alphas,
    }


def matched_id_switches(pred_rows, ref_rows, max_dist=40.0):
    """Identity switches of the prediction matched to a reference track.

    For each frame with a reference detection, take the nearest predicted
    detection within ``max_dist`` px; count how often its id changes between
    consecutive matched frames. The reference here is usually pseudo-GT
    (detector output), so this measures identity stability relative to that
    reference, not against human annotation.
    """
    pred_by_frame = defaultdict(list)
    for r in pred_rows:
        pred_by_frame[r["frame"]].append(r)
    matched_ids, matched_frames = [], 0
    for ref in sorted(ref_rows, key=lambda r: r["frame"]):
        cands = pred_by_frame.get(ref["frame"], [])
        if not cands:
            continue
        best = min(cands, key=lambda p: math.hypot(p["cx"] - ref["cx"], p["cy"] - ref["cy"]))
        if math.hypot(best["cx"] - ref["cx"], best["cy"] - ref["cy"]) <= max_dist:
            matched_ids.append(best["id"])
            matched_frames += 1
    switches = sum(1 for a, b in zip(matched_ids, matched_ids[1:]) if a != b)
    return {"matched_frames": matched_frames, "matched_id_switches": switches,
            "matched_track_ids": len(set(matched_ids))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pred", help="prediction track CSV")
    parser.add_argument("--gt", help="ground-truth track CSV (same format). "
                                     "NOTE: repo pointing CSVs are detector output, not human GT")
    parser.add_argument("--frames", type=int, help="total frames in video (default: max frame + 1)")
    parser.add_argument("--max-dist", type=float, default=30.0,
                        help="centre-distance matching threshold in px when boxes are absent")
    parser.add_argument("--json", help="also write metrics to this JSON file")
    args = parser.parse_args(argv)
    pred = load_tracks(args.pred)
    out = {"pred": str(args.pred), "summary": summary_metrics(pred, args.frames)}
    if args.gt:
        gt = load_tracks(args.gt)
        out["gt"] = str(args.gt)
        out["idf1"] = idf1(gt, pred, max_dist=args.max_dist)
        if _has_boxes(gt) and _has_boxes(pred):
            out["hota"] = hota(gt, pred)
        else:
            out["hota"] = None
            out["hota_note"] = "skipped: box sizes (w,h) missing in one of the CSVs"
    print(json.dumps(out, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    main()
