"""Ground-truth drone positions for the sample videos.

    python label_videos.py draft    # suggest a box for every sampled frame -> labels/<video>.json
    python label_videos.py compare  # find where the detector disagrees with the labels; changes no label
    python label_videos.py review   # check and correct them in the browser

A draft comes from the detector run at a higher resolution than the tracker uses, so it is not
independent evidence until a person has reviewed it. evaluate_tracking.py reports how much has been.
`draft` never touches a frame that was reviewed or corrected by hand.
"""

import argparse
import json
import math
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2

from cuts import SceneCuts

HERE = Path(__file__).parent
LABELS = HERE / "labels"
PAGE = HERE / "label_review.html"
DISAGREEMENT = HERE / "results" / "label_disagreement.json"
MODEL = "runs/drone/drone_yolo26s_20k/weights/best.pt"
STRIDE = {"drone": 15, "drone_short_1": 5, "drone_short_2": 5, "drone_short_3": 5}  # frames between labels


def load(stem):
    return json.loads((LABELS / f"{stem}.json").read_text())


def save(stem, data):
    path = LABELS / f"{stem}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)  # never leaves a half-written file behind


# The first pass over the labels was not careful enough to count, so every frame is reviewed again.
# Older decisions stay in the files, but only frames checked in this pass are treated as reviewed.
REVIEW_PASS = 2
# First..last frames of known trouble (issue #2), shown before everything else.
LOOK_CLOSELY = {"drone": [(1470, 1470), (4769, 4844)], "drone_short_3": [(31, 39)]}


def is_reviewed(label):
    return label.get("review_pass") == REVIEW_PASS


def video_path(stem):
    return HERE / "videos" / f"{stem}.mp4"


def read_frames(stem):
    cap = cv2.VideoCapture(str(video_path(stem)))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def best_box(model, frame, imgsz):
    b = model.predict(frame, conf=0.1, imgsz=imgsz, verbose=False)[0].boxes
    if len(b) == 0:
        return None, 0.0
    i = int(b.conf.argmax())
    return b.xyxy[i].tolist(), float(b.conf[i])


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def draft_video(model, stem, stride):
    """Suggest boxes on every `stride`-th frame and find the video's cuts."""
    old = load(stem)["frames"] if (LABELS / f"{stem}.json").exists() else {}
    # The drone is spliced from one place to another. A new track after a splice is correct, so the
    # evaluation needs to know where the cuts are.
    frames, cuts = {}, SceneCuts()
    for i, frame in enumerate(read_frames(stem)):
        h, w = frame.shape[:2]
        box, conf = best_box(model, frame, 640)
        cuts.update(frame, box and center(box))
        if i % stride == 0:
            hi, hi_conf = best_box(model, frame, 960)
            pick = hi if hi_conf >= 0.25 else (box if conf >= 0.25 else None)
            agree = (hi is None) == (box is None) and (hi is None or math.dist(center(hi), center(box)) < 5)
            frames[str(i)] = {"box": pick and [round(v, 1) for v in pick], "reviewed": False, "source": "detector",
                              "check": not agree or pick is None or max(conf, hi_conf) < 0.4}
    frames.update({k: v for k, v in old.items() if v["reviewed"] or v["source"] != "detector"})
    ordered = {k: frames[k] for k in sorted(frames, key=int)}
    save(stem, {"video": f"{stem}.mp4", "width": w, "height": h, "stride": stride, "cuts": cuts.frames, "frames": ordered})
    print(f"{stem}: {len(ordered)} frames, {sum(v['check'] for v in ordered.values())} doubtful, cuts at {cuts.frames}")


def overlap(a, b):
    """Intersection over union of two boxes; two frames without a drone agree completely."""
    if a is None or b is None:
        return float(a is b)
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def compare(model):
    """Save how well the detector, as the tracker uses it, overlaps each label. The review shows the worst first."""
    out = {}
    for stem in STRIDE:
        labels = load(stem)["frames"]
        out[stem] = {str(i): round(overlap(labels[str(i)]["box"], best_box(model, frame, 640)[0]), 3)
                     for i, frame in enumerate(read_frames(stem)) if str(i) in labels}
        print(f"{stem}: detector and label differ in {sum(v < 0.5 for v in out[stem].values())} of {len(labels)}")
    DISAGREEMENT.write_text(json.dumps(out, indent=1))


def labels_for_review():
    """Labels as the page shows them: with this pass's decisions, and the overlap with the detector."""
    overlaps = json.loads(DISAGREEMENT.read_text()) if DISAGREEMENT.exists() else {}
    body = {}
    for stem in STRIDE:
        if (LABELS / f"{stem}.json").exists():
            body[stem] = load(stem)
            for k, f in body[stem]["frames"].items():
                f.update(reviewed=is_reviewed(f), overlap=overlaps.get(stem, {}).get(k),
                         look=any(a <= int(k) <= b for a, b in LOOK_CLOSELY.get(stem, [])))
    return body


def valid_box(box, w, h):
    if box is None:
        return True
    return (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
            and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)


def apply_label(data, frame, box):
    """Record a person's decision on one frame. Raises ValueError on bad input."""
    if frame not in data["frames"]:
        raise ValueError("unknown frame")
    if not valid_box(box, data["width"], data["height"]):
        raise ValueError("bad box")
    data["frames"][frame].update(box=box and [round(v, 1) for v in box], reviewed=True, review_pass=REVIEW_PASS)


class ReviewHandler(BaseHTTPRequestHandler):
    images = {}  # stem -> {frame number: JPEG bytes}

    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/labels":
            self.reply(200, json.dumps(labels_for_review()).encode(), "application/json")
        elif len(parts) == 3 and parts[0] == "frame" and parts[1] in STRIDE and parts[2] in self.jpegs(parts[1]):
            self.reply(200, self.jpegs(parts[1])[parts[2]], "image/jpeg")
        else:
            self.reply(404, b"not found", "text/plain")

    def do_POST(self):
        # A JSON content type makes browsers block posts from other sites.
        if self.path != "/api/label" or self.headers.get("Content-Type") != "application/json":
            return self.reply(404, b"not found", "text/plain")
        try:
            msg = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10_000)))
            if msg["video"] not in STRIDE:
                raise ValueError("unknown video")
            data = load(msg["video"])
            apply_label(data, msg["frame"], msg["box"])
            save(msg["video"], data)
        except (ValueError, KeyError, TypeError) as e:
            return self.reply(400, str(e).encode(), "text/plain")
        self.reply(200, b"{}", "application/json")

    def jpegs(self, stem):
        if stem not in self.images:
            wanted = load(stem)["frames"]
            self.images[stem] = {str(i): cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                                 for i, f in enumerate(read_frames(stem)) if str(i) in wanted}
        return self.images[stem]

    def reply(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser moved on to another frame before this one arrived

    def log_message(self, *_):
        pass


def review(port, open_browser):
    # HTTPServer handles one request at a time, so label writes cannot interleave
    server = HTTPServer(("127.0.0.1", port), ReviewHandler)
    url = f"http://127.0.0.1:{port}/"
    print(f"review page: {url}  (Ctrl+C to stop; every decision is saved at once)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["draft", "compare", "review"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", help='where the detector runs, e.g. "cpu", "0" or "mps"')
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.command == "review":
        review(args.port, not args.no_browser)
        return
    from ultralytics import YOLO  # slow import, not needed for reviewing
    LABELS.mkdir(exist_ok=True)
    model = YOLO(HERE / MODEL)
    if args.device:
        model.overrides["device"] = args.device
    if args.command == "compare":
        return compare(model)
    for stem, stride in STRIDE.items():
        draft_video(model, stem, stride)


if __name__ == "__main__":
    main()
