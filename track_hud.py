"""Track drones and render an instrument-style tracking display.

Multi-target (Stage 2): every track ID gets its own Kalman filter, trail
and readout (tracking_state.py). All active targets are drawn; the
primary target gets the amber reticle, pointing vector and the
constant-velocity Kalman forecast (white, camera-motion compensated)
ending in an uncertainty region (~90% on tuning videos, ~84% held out at
1 s; see calibrate_forecast.py), while secondary targets get a muted
reticle with an ID/confidence tag and no forecast. The primary is chosen
with hysteresis so one high-confidence false detection cannot steal it
(see tracking_state.py for the policy and parameters).

Overlay: boresight with 5/10 degree rings, target reticles, measured
trails, forecast, and a readout strip with the primary's pan/tilt error.
Rendered at --scale x the source resolution. Outputs: the HUD video, the
primary-target *_hud_pointing.csv (original format, one row per frame),
and *_hud_tracks.csv with every target seen per frame.
"""

import argparse
import csv
import math
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (DEFAULT_MODEL, DEFAULT_SOURCE, DEFAULT_TRACKER, PROJECT_ROOT,
                    adjusted_tracker_config, forecast_label, require_ffmpeg, require_file,
                    resolve_path, validate_non_negative, validate_positive, validate_range)
from predict_motion import CameraMotion
from tracking_state import MultiTargetTracker, detections_from_boxes

HERE = PROJECT_ROOT
FONT_REGULAR = HERE / "fonts" / "B612-Regular.ttf"
FONT_BOLD = HERE / "fonts" / "B612-Bold.ttf"

# Palette (RGB for text, BGR for OpenCV). Colour carries meaning:
# amber = measured, ice = predicted, slate = lost, ink = panels, mist = labels.
AMBER_RGB, ICE_RGB, SLATE_RGB, MIST_RGB = (255, 176, 32), (232, 241, 248), (154, 167, 178), (143, 163, 179)
INK_RGB = (14, 26, 36)
bgr = lambda c: c[::-1]  # noqa: E731
AMBER, ICE, SLATE, INK = bgr(AMBER_RGB), bgr(ICE_RGB), bgr(SLATE_RGB), bgr(INK_RGB)

# The Kalman covariance is very conservative on these tracks (2-sigma held 99-100% of outcomes).
# Re-measured 2026-12-21 with calibrate_forecast.py (pseudo-GT pointing CSVs, hindsight camera
# motion): sigma=0.62 covers 90.9% at 1 s on the tuning videos (drone_short_1/2, n=548) but
# 84.1% on held-out drone.mp4+drone_short_3 (n=6090). Re-tuning on the same tuning videos gives
# sigma90=0.61, so the constant stays; the ellipse is ~85% held out, not 90%. A sigma near 0.83
# would hit 90% on the held-out set, but fitting it there would invalidate that set — collect
# more tuning videos before raising it. See results/baseline_report.md.
ELLIPSE_SIGMA = 0.62
SHIFT = 4  # sub-pixel drawing: coordinates carry 4 fractional bits, so the reticle glides instead of snapping
MINUS = "−"


def signed(v, digits=1):
    s = f"{abs(v):.{digits}f}"
    return ("+" if v >= 0 else MINUS) + s


class Layer:
    """Colour + alpha layer composited once per frame. Colour is drawn without anti-aliasing and
    slightly wider than the alpha, so anti-aliased edges never pick up dark halos."""

    def __init__(self, shape):
        self.col = np.zeros(shape, np.uint8)
        self.a = np.zeros(shape[:2], np.uint8)

    def line(self, p, q, color, alpha, th):
        cv2.line(self.col, p, q, color, th + 2, cv2.LINE_8, SHIFT)
        cv2.line(self.a, p, q, int(255 * alpha), th, cv2.LINE_AA, SHIFT)

    def circle(self, c, r, color, alpha, th):
        cv2.circle(self.col, c, r, color, -1 if th < 0 else th + 2, cv2.LINE_8, SHIFT)
        cv2.circle(self.a, c, r, int(255 * alpha), th, cv2.LINE_AA, SHIFT)

    def ellipse(self, c, axes, angle, color, alpha, th, start=0, end=360):
        cv2.ellipse(self.col, c, axes, angle, start, end, color, -1 if th < 0 else th + 2, cv2.LINE_8, SHIFT)
        cv2.ellipse(self.a, c, axes, angle, start, end, int(255 * alpha), th, cv2.LINE_AA, SHIFT)

    def rect(self, x1, y1, x2, y2, color, alpha):
        cv2.rectangle(self.col, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(self.a, (x1, y1), (x2, y2), int(255 * alpha), -1)

    def composite(self, img):
        a = self.a.astype(np.float32)[..., None] / 255.0
        return (img * (1 - a) + self.col * a).astype(np.uint8)


class Renderer:
    def __init__(self, w, h, scale, hfov, fps, title, subtitle, source_name, lead=1.0):
        self.S, self.w, self.h, self.fps = scale, w, h, fps
        self.lead = lead
        self.W, self.H = int(w * scale), int(h * scale)
        self.deg_per_px = hfov / w
        self.title, self.subtitle, self.source_name = title, subtitle, source_name
        u = scale  # 1 unit = 1 source pixel
        f = lambda path, size: ImageFont.truetype(str(path), round(size * u), layout_engine=ImageFont.Layout.RAQM)  # noqa: E731
        self.f_label = f(FONT_REGULAR, 8.5)
        self.f_value = f(FONT_REGULAR, 12)
        self.f_status = f(FONT_BOLD, 11)
        self.f_title = f(FONT_BOLD, 10.5)
        self.f_tag = f(FONT_BOLD, 9.5)
        self.f_small = f(FONT_REGULAR, 8)
        self.strip_h = round(35 * u)

    def P(self, p):
        return (int(round(p[0] * self.S * (1 << SHIFT))), int(round(p[1] * self.S * (1 << SHIFT))))

    def R(self, r):
        return int(round(r * self.S * (1 << SHIFT)))

    def u(self, v):
        return int(round(v * self.S))

    def _draw_target(self, L, texts, target, th1, th2):
        """Reticle + tag for one visible target.

        Primary: amber, with pointing vector from the boresight. Secondary:
        muted slate, tag only — colour carries meaning, and only the
        primary is the pointing reference.
        """
        primary = target["is_primary"]
        colour, colour_rgb = (AMBER, AMBER_RGB) if primary else (SLATE, SLATE_RGB)
        x1, y1, x2, y2 = target["box"]
        t = target["t"]
        half = max(14, (x2 - x1) / 2 + 6), max(14, (y2 - y1) / 2 + 6)
        bx1, by1, bx2, by2 = t[0] - half[0], t[1] - half[1], t[0] + half[0], t[1] + half[1]
        arm = min(half) * 0.55
        if primary:
            # Pointing vector from the boresight gap to the reticle edge.
            c = (self.w / 2, self.h / 2)
            d = math.dist(c, t)
            if d > min(half) + 16:
                ux, uy = (t[0] - c[0]) / d, (t[1] - c[1]) / d
                end = d - min(half)
                L.line(self.P((c[0] + ux * 17, c[1] + uy * 17)), self.P((c[0] + ux * end, c[1] + uy * end)), ICE, 0.5, th1)
        for cx, cy, sx, sy in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
            for q in ((cx + sx * arm, cy), (cx, cy + sy * arm)):
                L.line(self.P((cx, cy)), self.P(q), INK, 0.35, th2 + self.u(1.2))  # contrast underlay
        for cx, cy, sx, sy in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
            for q in ((cx + sx * arm, cy), (cx, cy + sy * arm)):
                L.line(self.P((cx, cy)), self.P(q), colour, 1.0 if primary else 0.8, th2)
        L.circle(self.P(t), self.R(1.3), colour, 1.0, -1)

        # Compact tag: identity and confidence only; angles live in the readout strip.
        tag_x = bx2 + 5 if bx2 + 60 < self.w else bx1 - 5 - 50
        tag_y = by1
        L.rect(self.u(tag_x), self.u(tag_y), self.u(tag_x + 46), self.u(tag_y + 24), INK, 0.6)
        texts.append(((self.u(tag_x + 4), self.u(tag_y + 3)), f"ID {target['id']}", self.f_tag, colour_rgb, "la"))
        texts.append(((self.u(tag_x + 4), self.u(tag_y + 13.5)), f"{target['conf']:.2f}", self.f_small, MIST_RGB, "la"))

    def draw(self, src, st):
        S = self.S
        img = cv2.resize(src, (self.W, self.H), interpolation=cv2.INTER_CUBIC) if S != 1 else src.copy()
        L = Layer(img.shape)
        texts = []  # (xy, text, font, rgb, anchor)
        c = (self.w / 2, self.h / 2)
        th1, th2 = max(1, self.u(0.75)), max(2, self.u(1.1))

        # Forecast region geometry. Its faint fill goes down first: the layer keeps the last alpha
        # written, so anything drawn before a fill would be erased inside it.
        if st["forecast"] is not None:
            (x, y), Pc = st["forecast"][-1]
            vals, vecs = np.linalg.eigh(Pc)
            axes = tuple(self.R(min(ELLIPSE_SIGMA * math.sqrt(max(v, 0)), self.w)) for v in vals[::-1])
            angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
            L.ellipse(self.P((x, y)), axes, angle, ICE, 0.08, -1)

        # Angular scale: short arcs at 5 and 10 degrees off-axis (full circles would compete with
        # the forecast region, which is the only closed shape on screen).
        for deg in (5, 10):
            r = deg / self.deg_per_px
            for a0 in (0, 90, 180, 270):
                L.ellipse(self.P(c), (self.R(r), self.R(r)), 0, ICE, 0.45, th1, a0 - 7, a0 + 7)
            texts.append(((self.u(c[0] + r + 3), self.u(c[1] - 3)), f"{deg}°", self.f_small, MIST_RGB, "ls"))

        # Boresight.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            L.line(self.P((c[0] + dx * 5, c[1] + dy * 5)), self.P((c[0] + dx * 15, c[1] + dy * 15)), ICE, 0.95, th2)

        # Measured trails, fading with age. Primary amber, secondaries slate.
        for target in st["targets"]:
            pts = target["trail"]
            colour = AMBER if target["is_primary"] else SLATE
            base_alpha = 0.15 if target["is_primary"] else 0.08
            for i in range(1, len(pts)):
                a = i / len(pts)
                L.line(self.P(pts[i - 1]), self.P(pts[i]), colour,
                       base_alpha + 0.75 * a, max(1, self.u(0.5 + a)))

        # Forecast.
        if st["forecast"] is not None:
            fc = st["forecast"]
            n = len(fc)
            for i in range(2, n, 3):
                L.circle(self.P(fc[i][0]), self.R(1.1), ICE, 0.9 * (1 - i / n) + 0.25, -1)
            for k in range(24):
                L.ellipse(self.P((x, y)), axes, angle, ICE, 0.6, th1, k * 15, k * 15 + 8)

        # Reticles for every visible target, secondaries first (hud_state
        # sorts them that way) so the primary ends up on top.
        for target in st["targets"]:
            if target["hit"]:
                self._draw_target(L, texts, target, th1, th2)
        if st["search"] is not None:
            s = st["search"]
            for k in range(12):
                L.ellipse(self.P(s), (self.R(16), self.R(16)), 0, SLATE, 0.9, th2, k * 30, k * 30 + 16)

        # Title block.
        L.rect(0, 0, self.W, self.u(30), INK, 0.45)
        texts.append(((self.u(10), self.u(6)), self.title, self.f_title, ICE_RGB, "la"))
        texts.append(((self.u(10), self.u(18)), self.subtitle, self.f_small, MIST_RGB, "la"))
        texts.append(((self.W - self.u(10), self.u(6)), self.source_name, self.f_small, MIST_RGB, "ra"))

        # Readout strip.
        y0 = self.H - self.strip_h
        L.rect(0, y0, self.W, self.H, INK, 0.72)
        L.rect(0, y0, self.W, y0 + max(1, self.u(0.5)), ICE, 0.18)
        if st["hit"]:
            status, scol = "Tracking", AMBER_RGB
        elif st["search"] is not None:
            status, scol = "Searching", SLATE_RGB
        else:
            status, scol = "No target", SLATE_RGB
        n_targets = sum(1 for t in st["targets"] if t["hit"])
        if n_targets > 1:
            status = f"{status} · {n_targets} targets"
        dot = (self.u(14), y0 + self.strip_h // 2)
        cv2.circle(L.col, dot, self.u(3.2), bgr(scol), -1)
        cv2.circle(L.a, dot, self.u(3.2), 255, -1, cv2.LINE_AA)
        texts.append(((self.u(22), y0 + self.strip_h // 2), status, self.f_status, scol, "lm"))

        dash = "—"
        v = st["readout"]
        fields = [
            ("Target", f"ID {st['id']}" if st["hit"] else dash),
            ("Confidence", f"{v['conf']:.2f}" if st["hit"] else dash),
            ("Pan", f"{signed(v['pan'])}°" if st["hit"] else dash),
            ("Tilt", f"{signed(v['tilt'])}°" if st["hit"] else dash),
            ("Off-axis", f"{v['err']:.1f}°" if st["hit"] else dash),
            ("Forecast", forecast_label(self.lead) if st["forecast"] is not None else dash),
        ]
        col_x = [100, 160, 232, 292, 352, 420]
        for (label, value), x in zip(fields, col_x):
            texts.append(((self.u(x), y0 + self.u(7)), label, self.f_label, MIST_RGB, "la"))
            vcol = ICE_RGB if value != dash else SLATE_RGB
            texts.append(((self.u(x), y0 + self.u(18)), value, self.f_value, vcol, "la"))
        secs = st["frame"] / self.fps
        texts.append(((self.W - self.u(10), y0 + self.u(7)), f"Frame {st['frame']}", self.f_label, MIST_RGB, "ra"))
        texts.append(((self.W - self.u(10), y0 + self.u(18)), f"{int(secs // 60)}:{secs % 60:04.1f}", self.f_value, ICE_RGB, "ra"))

        img = L.composite(img)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for xy, s, font, rgb, anchor in texts:
            d.text(xy, s, font=font, fill=rgb, anchor=anchor, features=["tnum"])
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def pick_target(boxes, prev_id):
    """Legacy single-target choice, kept for compatibility/tests.

    Stage 2 superseded this with tracking_state.MultiTargetTracker
    (per-ID state + primary hysteresis); run() no longer uses it.
    """
    if len(boxes) == 0:
        return None
    ids = boxes.id.int().tolist() if boxes.id is not None else [-1] * len(boxes)
    confs = boxes.conf.tolist()
    xyxy = boxes.xyxy.tolist()
    i = ids.index(prev_id) if prev_id in ids else max(range(len(confs)), key=confs.__getitem__)
    return ids[i], confs[i], xyxy[i]


def run(results, args, fps, raw_path, rows, track_rows=None):
    """Render every frame to raw_path and fill rows. Returns True if the viewer quit early.

    ``rows`` gets one primary-target pointing row per frame (original
    format); ``track_rows``, if given, gets one row per target seen.
    The MultiTargetTracker is attached as ``run.tracker`` for the summary.
    """
    writer = renderer = None
    cam = CameraMotion()
    tracker = MultiTargetTracker(
        fps=fps, q=args.q, trail_s=args.trail_s,
        lost_timeout_s=args.lost_timeout_s,
        primary_grace_s=args.primary_grace_s,
        challenger_margin=args.challenger_margin,
        challenger_sustain_s=args.challenger_sustain_s,
        primary_id=args.primary_id)
    run.tracker = tracker

    try:
        for frame, r in enumerate(results):
            h, w = r.orig_img.shape[:2]
            if renderer is None:
                renderer = Renderer(w, h, args.scale, args.hfov, fps, "Drone tracking",
                                    "YOLO26s detector, BoT-SORT tracker, Kalman forecast",
                                    Path(args.source).name, lead=args.lead)
                writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (renderer.W, renderer.H))
                if not writer.isOpened():
                    raise RuntimeError(f"could not open video writer for {raw_path} "
                                       f"({renderer.W}x{renderer.H} @ {fps} fps)")

            # Camera motion first: every track's filter and trail is warped
            # into the current frame's coordinates inside tracker.update().
            A = cam(r.orig_img)
            visible_ids, _relinked = tracker.update(
                frame, detections_from_boxes(r.boxes), A, w, h, args.hfov)

            rows.append(tracker.pointing_row(frame))
            if track_rows is not None:
                track_rows.extend(tracker.all_tracks_rows(frame, visible_ids))

            img = renderer.draw(r.orig_img, tracker.hud_state(frame, args.lead))
            writer.write(img)
            if args.show:
                cv2.imshow("drone tracking", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return True
        return False
    finally:
        if writer is not None:
            writer.release()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"trained weights (default: {DEFAULT_MODEL.relative_to(HERE)})")
    parser.add_argument("--source", default=None,
                        help=f"input video (default: {DEFAULT_SOURCE.relative_to(HERE)})")
    parser.add_argument("--conf", type=float, default=0.1, help="detector confidence threshold, 0-1")
    parser.add_argument("--tracker", default=None,
                        help=f"tracker config YAML (default: {DEFAULT_TRACKER.relative_to(HERE)})")
    parser.add_argument("--hfov", type=float, default=60.0, help="camera horizontal field of view, degrees (5-180)")
    parser.add_argument("--trail-s", type=float, default=1.5,
                        help="measured-trail length in seconds (converted with the video FPS)")
    parser.add_argument("--trail", type=int, default=None,
                        help="deprecated: trail length in frames; overrides --trail-s using the video FPS")
    parser.add_argument("--lead", type=float, default=1.0, help="forecast horizon drawn, seconds (0 = off)")
    parser.add_argument("--lost-timeout-s", type=float, default=5.0,
                        help="seconds a lost track's state is kept for re-linking before it expires")
    parser.add_argument("--primary-grace-s", type=float, default=1.0,
                        help="seconds the primary may be lost before another visible target takes over")
    parser.add_argument("--challenger-margin", type=float, default=0.15,
                        help="confidence advantage a challenger needs over the primary to take over")
    parser.add_argument("--challenger-sustain-s", type=float, default=0.5,
                        help="seconds that advantage must be sustained before the primary switches")
    parser.add_argument("--primary-id", type=int, default=None,
                        help="pin this track ID as primary whenever it is alive (manual override)")
    parser.add_argument("--tracker-buffer-s", type=float, default=5.0,
                        help="tracker lost-track buffer in seconds; written into a generated "
                             "tracker config as frames at the video FPS")
    parser.add_argument("--q", type=float, default=1.0, help="Kalman process noise (tuned by predict_motion.py)")
    parser.add_argument("--scale", type=float, default=2.0, help="output resolution multiplier")
    parser.add_argument("--show", action="store_true", help="display frames live (q to quit)")
    return parser


def parse_args(argv=None):
    """Parse and validate arguments before any heavy model loading."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_range("--conf", args.conf, 0.0, 1.0)
        validate_range("--hfov", args.hfov, 5.0, 180.0)
        validate_non_negative("--lead", args.lead)
        validate_non_negative("--trail-s", args.trail_s)
        if args.trail is not None:
            validate_non_negative("--trail", args.trail)
        validate_positive("--lost-timeout-s", args.lost_timeout_s)
        validate_non_negative("--primary-grace-s", args.primary_grace_s)
        validate_range("--challenger-margin", args.challenger_margin, 0.0, 1.0)
        validate_non_negative("--challenger-sustain-s", args.challenger_sustain_s)
        validate_positive("--tracker-buffer-s", args.tracker_buffer_s)
        validate_positive("--q", args.q)
        validate_positive("--scale", args.scale)
        args.model = require_file(resolve_path(args.model, DEFAULT_MODEL), "model file")
        args.source = require_file(resolve_path(args.source, DEFAULT_SOURCE), "source video")
        args.tracker = require_file(resolve_path(args.tracker, DEFAULT_TRACKER), "tracker config")
        require_file(FONT_REGULAR, "HUD font")
        require_file(FONT_BOLD, "HUD font")
        require_ffmpeg()
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"error: could not open source video: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        fps = 30
    if args.trail is not None:  # deprecated frames option -> seconds at this FPS
        args.trail_s = args.trail / fps

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stem = args.source.stem
    raw_path = out_dir / f"{stem}_hud_raw.mp4"
    out_path = out_dir / f"{stem}_hud.mp4"
    csv_path = out_dir / f"{stem}_hud_pointing.csv"
    tracks_csv_path = out_dir / f"{stem}_hud_tracks.csv"
    # Tracker buffer is expressed in seconds; generate the frame value for
    # this video's FPS instead of assuming 30 fps in the shipped YAML.
    tracker_cfg = adjusted_tracker_config(args.tracker, fps, args.tracker_buffer_s, out_dir)

    from ultralytics import YOLO  # heavy import, after validation

    model = YOLO(str(args.model))
    results = model.track(source=str(args.source), conf=args.conf, tracker=str(tracker_cfg),
                          persist=True, stream=True, verbose=False)

    rows, track_rows = [], []
    try:
        stopped_early = run(results, args, fps, raw_path, rows, track_rows)
    except KeyboardInterrupt:
        stopped_early = True
    finally:
        cv2.destroyAllWindows()

    if stopped_early:
        # A partial run must not overwrite the saved full-length video and CSV.
        raw_path.unlink(missing_ok=True)
        print(f"stopped early after {len(rows)} frames; kept the existing {out_path.name}")
        return

    with open(csv_path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["frame", "track_id", "conf", "cx", "cy", "pan_deg", "tilt_deg"])
        cw.writerows(rows)
    with open(tracks_csv_path, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["frame", "track_id", "is_primary", "conf", "cx", "cy", "pan_deg", "tilt_deg"])
        cw.writerows(track_rows)

    # Re-encode to H.264 so the video plays in browsers and most players.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-c:v", "libx264",
                    "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_path)], check=True)
    raw_path.unlink()
    tracked = sum(1 for row in rows if row[1] != "")
    n_ids = len({row[1] for row in track_rows})
    print(f"{len(rows)} frames, primary tracked in {tracked} ({100 * tracked / max(len(rows), 1):.1f}%), "
          f"{n_ids} track IDs, {run.tracker.relinks} re-links")
    print(f"saved {out_path}, {csv_path} and {tracks_csv_path}")


if __name__ == "__main__":
    main()
