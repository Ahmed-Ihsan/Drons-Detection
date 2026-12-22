"""Track a drone and render an instrument-style tracking display.

Overlay: boresight with 5/10 degree rings, target reticle, pointing vector, measured trail (amber),
constant-velocity Kalman forecast (white, camera-motion compensated) ending in a calibrated
~90% region, and a readout strip with pan/tilt error. Rendered at --scale x the source resolution.

    python track_hud.py --source videos/drone_short_1.mp4      # a video file
    python track_hud.py --source 0 --show                       # a live camera; q or Ctrl+C stops it
"""

import argparse
import csv
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from camera import Camera
from live import PointingLog, RateMeter, choose_fps, is_live, output_stem, parse_source, source_name
from tracking import DISTANCE, TargetFollower, track_frames

HERE = Path(__file__).parent
FONT_REGULAR = HERE / "fonts" / "B612-Regular.ttf"
FONT_BOLD = HERE / "fonts" / "B612-Bold.ttf"

# Palette (RGB for text, BGR for OpenCV). Colour carries meaning:
# amber = measured, ice = predicted, slate = lost, ink = panels, mist = labels.
AMBER_RGB, ICE_RGB, SLATE_RGB, MIST_RGB = (255, 176, 32), (232, 241, 248), (154, 167, 178), (143, 163, 179)
INK_RGB = (14, 26, 36)
bgr = lambda c: c[::-1]  # noqa: E731
AMBER, ICE, SLATE, INK = bgr(AMBER_RGB), bgr(ICE_RGB), bgr(SLATE_RGB), bgr(INK_RGB)

# The Kalman covariance is very conservative on these tracks (2-sigma held 99-100% of outcomes).
# 0.62 sigma was calibrated on drone_short_1/2 for 90% coverage at 1 s; it held 84-86% on the
# held-out videos (drone.mp4, drone_short_3.mp4).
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
    def __init__(self, camera, scale, fps, lead, title, subtitle, source_name):
        w, h = camera.width, camera.height
        self.S, self.w, self.h, self.fps = scale, w, h, fps
        self.camera, self.lead = camera, lead
        self.W, self.H = int(w * scale), int(h * scale)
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
            r = self.camera.radius(deg)
            for a0 in (0, 90, 180, 270):
                L.ellipse(self.P(c), (self.R(r), self.R(r)), 0, ICE, 0.45, th1, a0 - 7, a0 + 7)
            texts.append(((self.u(c[0] + r + 3), self.u(c[1] - 3)), f"{deg}°", self.f_small, MIST_RGB, "ls"))

        # Boresight.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            L.line(self.P((c[0] + dx * 5, c[1] + dy * 5)), self.P((c[0] + dx * 15, c[1] + dy * 15)), ICE, 0.95, th2)

        # Measured trail, fading with age.
        pts = st["trail"]
        for i in range(1, len(pts)):
            a = i / len(pts)
            L.line(self.P(pts[i - 1]), self.P(pts[i]), AMBER, 0.15 + 0.75 * a, max(1, self.u(0.5 + a)))

        # Forecast.
        if st["forecast"] is not None:
            fc = st["forecast"]
            n = len(fc)
            for i in range(2, n, 3):
                L.circle(self.P(fc[i][0]), self.R(1.1), ICE, 0.9 * (1 - i / n) + 0.25, -1)
            for k in range(24):
                L.ellipse(self.P((x, y)), axes, angle, ICE, 0.6, th1, k * 15, k * 15 + 8)

        if st["hit"]:
            x1, y1, x2, y2 = st["box"]
            t = st["t"]
            half = max(14, (x2 - x1) / 2 + 6), max(14, (y2 - y1) / 2 + 6)
            bx1, by1, bx2, by2 = t[0] - half[0], t[1] - half[1], t[0] + half[0], t[1] + half[1]
            arm = min(half) * 0.55
            # Pointing vector from the boresight gap to the reticle edge.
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
                    L.line(self.P((cx, cy)), self.P(q), AMBER, 1.0, th2)
            L.circle(self.P(t), self.R(1.3), AMBER, 1.0, -1)

            # Compact tag: identity and confidence only; angles live in the readout strip.
            tag_x = bx2 + 5 if bx2 + 60 < self.w else bx1 - 5 - 50
            tag_y = by1
            L.rect(self.u(tag_x), self.u(tag_y), self.u(tag_x + 46), self.u(tag_y + 24), INK, 0.6)
            texts.append(((self.u(tag_x + 4), self.u(tag_y + 3)), f"ID {st['id']}", self.f_tag, AMBER_RGB, "la"))
            texts.append(((self.u(tag_x + 4), self.u(tag_y + 13.5)), f"{st['readout']['conf']:.2f}", self.f_small, MIST_RGB, "la"))
        elif st["search"] is not None:
            s = st["search"]
            for k in range(12):
                L.ellipse(self.P(s), (self.R(16), self.R(16)), 0, SLATE, 0.9, th2, k * 30, k * 30 + 16)

        # Title block.
        L.rect(0, 0, self.W, self.u(30), INK, 0.45)
        texts.append(((self.u(10), self.u(6)), self.title, self.f_title, ICE_RGB, "la"))
        texts.append(((self.u(10), self.u(18)), self.subtitle, self.f_small, MIST_RGB, "la"))
        texts.append(((self.W - self.u(10), self.u(6)), self.source_name, self.f_small, MIST_RGB, "ra"))
        if st.get("rate"):
            texts.append(((self.W - self.u(10), self.u(18)), st["rate"], self.f_small, MIST_RGB, "ra"))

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
            ("Forecast", f"{self.lead:.1f} s ahead" if st["forecast"] is not None else dash),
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


TRACKER_NAMES = {"distance": "distance", "botsort_drone": "BoT-SORT", "bytetrack_drone": "ByteTrack"}
READOUT_SMOOTHING = 0.35
STATUS_EVERY_S = 5.0  # how often a live run prints its frame rate and delay
RATE_MISMATCH = 0.25  # warn when frames arrive this much slower or faster than the assumed rate


def run(frames, args, fps, raw_path, rows, meter=None):
    """Follow the target through `frames` and fill rows; render to raw_path unless it is None.

    rows: anything with append(), e.g. a list, or a PointingLog that writes each row as it comes.
    meter: a RateMeter for a live source; its frame rate and delay go on the display and the terminal.
    Returns True if the viewer quit early.
    """
    writer = renderer = camera = follower = None
    readout = None  # smoothed numbers for the strip, so digits don't flicker every frame
    restarts, search = 0, None
    next_status, warned = time.perf_counter() + STATUS_EVERY_S, False
    frames = iter(frames)
    frame = -1

    try:
        while True:
            t0 = time.perf_counter()
            try:
                img, boxes, motion = next(frames)
            except StopIteration:
                return False
            frame += 1
            if camera is None:
                h, w = img.shape[:2]
                camera = Camera(w, h, args.hfov)
                follower = TargetFollower(fps, w, q=args.q, trail=args.trail)
                if raw_path is not None or args.show:
                    name = TRACKER_NAMES.get(Path(args.tracker).stem, Path(args.tracker).stem)
                    renderer = Renderer(camera, args.scale, fps, args.lead, "Drone tracking",
                                        f"YOLO26s detector, {name} tracker, Kalman forecast", source_name(args.source))
                if raw_path is not None:
                    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (renderer.W, renderer.H))

            hit = follower.update(boxes, motion)
            st = {"frame": frame, "hit": hit is not None, "id": None, "conf": None, "box": None, "t": None,
                  "search": None, "forecast": None, "trail": None, "readout": None,
                  "rate": meter.text() if meter is not None else None}
            if hit:
                t = hit.center
                pan, tilt = camera.off_axis(*t)
                now = {"pan": pan, "tilt": tilt, "err": math.hypot(pan, tilt), "conf": hit.conf}
                if readout is None or follower.restarts != restarts:
                    readout, restarts = now, follower.restarts
                else:
                    readout = {k: readout[k] + READOUT_SMOOTHING * (now[k] - readout[k]) for k in now}
                st.update(id=hit.id, conf=hit.conf, box=hit.box, t=t, readout=readout)
                search = t
                rows.append([frame, hit.id, f"{hit.conf:.3f}", f"{t[0]:.2f}", f"{t[1]:.2f}", f"{pan:.3f}", f"{tilt:.3f}"])
            else:
                search = follower.expected or search  # where the drone should be now, not where it was
                if search and follower.lost < fps * 2:
                    st["search"] = search
                rows.append([frame, "", "", "", "", "", ""])

            quit_now = False
            if renderer is not None:
                if args.lead > 0:
                    st["forecast"] = follower.forecast(max(3, round(args.lead * fps)))
                st["trail"] = list(follower.trail)
                out = renderer.draw(img, st)
                if writer is not None:
                    writer.write(out)
                if args.show:
                    cv2.imshow("drone tracking", out)
                    quit_now = cv2.waitKey(1) & 0xFF == ord("q")

            if meter is not None:
                meter.tick(time.perf_counter() - t0)
                now = time.perf_counter()
                if now >= next_status:
                    next_status = now + STATUS_EVERY_S
                    print(f"frame {frame}: {meter.text()}", flush=True)
                    if not warned and meter.fps and abs(meter.fps / fps - 1) > RATE_MISMATCH:
                        warned = True
                        print(f"  frames arrive at {meter.fps:.1f} fps but the forecast assumes {fps:.1f}; "
                              f"for steadier forecasts restart with --fps {meter.fps:.0f}", flush=True)
            if quit_now:
                return True
    finally:
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/drone/drone_yolo26s_20k/weights/best.pt")
    parser.add_argument("--source", default="videos/drone.mp4",
                        help="video file, camera number (0 = first webcam) or stream URL")
    parser.add_argument("--fps", type=float, default=None,
                        help="frame rate to assume; default: the file's own, or measured for a camera")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--tracker", default=DISTANCE,
                        help='"distance" (default) or an Ultralytics tracker YAML, e.g. configs/botsort_drone.yaml')
    parser.add_argument("--hfov", type=float, default=60.0, help="camera horizontal field of view, degrees")
    parser.add_argument("--trail", type=int, default=45, help="trail length in frames")
    parser.add_argument("--lead", type=float, default=1.0, help="forecast horizon drawn, seconds (0 = off)")
    parser.add_argument("--q", type=float, default=1.0, help="Kalman process noise (tuned by predict_motion.py)")
    parser.add_argument("--scale", type=float, default=2.0, help="output resolution multiplier")
    parser.add_argument("--show", action="store_true", help="display frames live (q to quit)")
    parser.add_argument("--no-video", action="store_true", help="write only the pointing CSV; much faster")
    args = parser.parse_args()

    source = parse_source(args.source)
    live = is_live(source)
    fps, how = choose_fps(source, args.fps, cv2.VideoCapture)
    print(f"{source_name(source)}: {fps:.1f} fps ({how})")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stem = output_stem(source)
    raw_path = out_dir / f"{stem}_hud_raw.mp4"
    out_path = out_dir / f"{stem}_hud.mp4"
    csv_path = out_dir / f"{stem}_hud_pointing.csv"

    model = YOLO(args.model)
    frames = track_frames(model, source, args.tracker, args.conf, fps, q=args.q)

    if live:
        run_live(frames, args, fps, None if args.no_video else raw_path, out_path, csv_path)
        return

    rows = []
    try:
        stopped_early = run(frames, args, fps, None if args.no_video else raw_path, rows)
    except KeyboardInterrupt:
        stopped_early = True
    finally:
        if args.show:  # headless OpenCV builds (servers, CI, a Jetson without a desktop) have no windows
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

    if not args.no_video:
        encode(raw_path, out_path)
    tracked = sum(1 for row in rows if row[1] != "")
    print(f"{len(rows)} frames, target tracked in {tracked} ({100 * tracked / max(len(rows), 1):.1f}%)")
    print(f"saved {csv_path}" if args.no_video else f"saved {out_path} and {csv_path}")


def encode(raw_path, out_path, time_scale=1.0):
    """Re-encode to H.264 so the video plays in browsers and most players, then delete the raw file.

    time_scale stretches the timestamps, for a live recording whose frames came slower than assumed.
    """
    scale = ["-itsscale", f"{time_scale:.6f}"] if abs(time_scale - 1) > 1e-3 else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *scale, "-i", str(raw_path), "-c:v", "libx264",
                    "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out_path)], check=True)
    raw_path.unlink()


def run_live(frames, args, fps, raw_path, out_path, csv_path):
    """A live source has no end: q or Ctrl+C is how it stops, and everything recorded until then is kept.

    The pointing CSV is written row by row, so it is complete up to the last frame even if the
    process is killed, and no rows pile up in memory.
    """
    meter = RateMeter()
    start = time.perf_counter()
    print("press q in the window, or Ctrl+C here, to stop", flush=True)
    with PointingLog(csv_path) as log:
        try:
            run(frames, args, fps, raw_path, log, meter)
        except KeyboardInterrupt:
            pass
        finally:
            if args.show:
                cv2.destroyAllWindows()
    elapsed = time.perf_counter() - start
    print(f"{log.frames} frames in {elapsed:.0f} s, target tracked in {log.tracked} "
          f"({100 * log.tracked / max(log.frames, 1):.1f}%)")
    if raw_path is not None and raw_path.exists() and log.frames:
        real_fps = log.frames / elapsed if elapsed > 0 else fps
        encode(raw_path, out_path, time_scale=fps / real_fps)  # play back at the speed it was recorded
        print(f"saved {out_path} and {csv_path}")
    else:
        if raw_path is not None:
            raw_path.unlink(missing_ok=True)
        print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
