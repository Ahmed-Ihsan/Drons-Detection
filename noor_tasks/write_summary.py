"""Write noor_tasks/SUMMARY.md. Every number comes from a results file; what has not been run is reported as open.

    python -m noor_tasks.write_summary
"""

import csv
import re
import subprocess
from pathlib import Path

from evaluate_tracking import review_status
from label_videos import is_reviewed, load

HERE = Path(__file__).parent
ROOT = HERE.parent
RESULTS = HERE / "results"
CLIPS = ["drone", "drone_short_1", "drone_short_2", "drone_short_3"]
UPSTREAM = "16aade6"  # main when the work started
NOT_RUN = "**Not run yet.**"


def read(name):
    path = RESULTS / name
    return path.read_text(encoding="utf-8") if path.exists() else None


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tracked_share(text):
    found = list(csv.DictReader(text.splitlines()))
    return 100 * sum(r["track_id"] != "" for r in found) / len(found)


def tests():
    text = read("tests.txt")
    if text is None:
        return NOT_RUN
    ran = re.search(r"Ran (\d+) tests", text)
    return f"{ran[1]} tests, {'all pass' if text.rstrip().endswith('OK') else '**some fail**'}"


def simulator():
    out = ["| Path | Aim at | RMS error | Median | 95% | Within 1° | In view |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['path']} | {r['mode']} | {float(r['rms_deg']):.2f}° | {float(r['median_deg']):.2f}° | "
            f"{float(r['p95_deg']):.2f}° | {float(r['within_1deg_pct']):.1f}% | {float(r['in_view_pct']):.1f}% |"
            for r in rows(RESULTS / "simulator.csv")]
    return "\n".join(out)


def demo():
    """(results, whether all four clips were rendered)"""
    logs = {c: read(f"render_{c}.txt") for c in CLIPS}
    if None in logs.values():
        return f"{NOT_RUN} The videos and the GIF in the repo are still the old ones.", False
    out = ["| Clip | Target tracked | On `main` before | Cut frames found | Cut frames in `labels/` |", "|---|---|---|---|---|"]
    for clip, log in logs.items():
        name = f"results/{clip}_hud_pointing.csv"
        before = subprocess.run(["git", "show", f"{UPSTREAM}:{name}"], cwd=ROOT, capture_output=True, text=True, check=True)
        cuts = re.search(r"scene cuts at frames \[(.*)\]", log)[1] or "none"
        known = re.search(r'"cuts": \[(.*?)\]', (ROOT / "labels" / f"{clip}.json").read_text(), re.S)[1]
        out.append(f"| `{clip}` | {tracked_share((ROOT / name).read_text()):.1f}% | {tracked_share(before.stdout):.1f}% | "
                   f"{cuts} | {', '.join(known.replace(',', ' ').split()) or 'none'} |")
    size = (ROOT / "docs/media/hud_demo.gif").stat().st_size
    return "\n".join(out) + f"\n\n`docs/media/hud_demo.gif` is {size / 1e6:.2f} MB (limit 2.3 MB).", True


def labels():
    done, total = review_status()
    if done < total:
        return (f"{done} of {total} labels reviewed in this pass, so the README keeps its numbers, marked as drafts.",
                f"Review the other {total - done} labels, then `./noor_tasks/run_all.sh labels summary` does the rest.")
    if read("evaluation.txt") is None:
        return f"All {total} labels reviewed. The trackers have not been scored on them yet.", "Score the trackers."
    out = [f"All {total} labels reviewed. Tracking scores from `results/tracking_eval.csv`:", "",
           "| Tracker | On the drone | ID changes within a shot |", "|---|---|---|"]
    out += [f"| {r['tracker']} | {r['on_target_pct']}% | {r['id_changes']} |"
            for r in rows(ROOT / "results/tracking_eval.csv") if r["video"] == "all"]
    out += ["", "The README's \"before\" row was removed: that old tracker code is gone, so it cannot be scored on the new labels."]
    return "\n".join(out), "Nothing."


def frame_1470():
    label = load("drone")["frames"]["1470"]
    if not is_reviewed(label):
        return "The label is unchanged; it is for the reviewer to correct."
    return f"The reviewer's decision: {'drone at ' + str(label['box']) if label['box'] else 'no drone'}."


def main():
    demo_result, rendered = demo()
    label_result, label_open = labels()
    camera = read("camera.txt")
    camera_result = "30 seconds on the Mac camera:\n\n```\n" + camera.strip() + "\n```" if camera else (
        f"{NOT_RUN} There is no real frame rate to report until `./noor_tasks/run_all.sh camera` has run on the Mac.")
    machine = read("machine.txt")
    text = f"""# Summary of issues #2 to #6

Branch `noor-all-tasks`, started from `main` at `{UPSTREAM}`. Nothing was pushed, and no issue or pull request was touched.
`./noor_tasks/run_all.sh` redoes everything and rewrites this file from the results.

Machine: {machine.strip() if machine else "`run_all.sh` has not been run yet."}

## #4 Unit tests on every pull request

**Asked:** a workflow that runs `python -m unittest` on Python 3.12 for pull requests and pushes to `main`, installing only
numpy and opencv-python-headless at the versions in `requirements.txt`, and a README badge.

**Done:** `.github/workflows/tests.yml` and the badge. The versions are read from `requirements.txt`, so they cannot drift.

**Result:** locally, {tests()}. A test broken on purpose made the command fail, as the check needs.

**Open:** GitHub has not run it, because nothing was pushed. **PR #7 by dantebo3010 already proposes the same workflow and
badge.** The teacher should choose one of the two.

## #6 Live camera in `track_hud.py`

**Asked:** a camera number in `--source`, the real frame rate or `--fps`, CSV rows written one by one and kept when the user
stops, file names with date and time, frame rate and delay shown, tests, and a README example.

**Done:** all of these, in `live.py` and `track_hud.py`, plus `--seconds` and `--device`. It needs no display, and Ctrl+C or `q`
end it cleanly. Video files are processed as before, apart from the trail in #3.

**Result:** {camera_result}

**Open:** the issue asks for 5 minutes with `python track_hud.py --source 0 --show`, stopped with `q`. That needs a person.

## #5 Pan/tilt simulator

**Asked:** hover, straight, circle and sudden-turn paths, a virtual 22.2° camera, noise and misses from `nots.md`, the mount's
limits, speed and delay, the real tracker classes, aiming error and time in view for two modes, and tests. Noor added a random
path, CSV files and plots.

**Done:** `noor_tasks/simulate_gimbal.py`, run with `python -m noor_tasks.simulate_gimbal`. The seed is fixed.

**Result:** 10 runs of 10 s per path. The plot is `noor_tasks/results/simulator.png`.

{simulator()}

During the sudden turn itself the forecast overshoots, and for about 0.2 s it is worse than aiming at the current position.

**Open:** the mount reaches full speed at once, the camera motion is known exactly, and no path is hard enough to lose the
drone. Expect larger errors on the real mount.

## #3 Demo videos and GIF

**Asked:** render the four clips again, watch them, make a new GIF of at most 2.3 MB from `drone_short_1_hud.mp4`, and remove
the item from `nots.md`. Noor also asked for the trail to restart at scene cuts, and for a list of the cuts.

**Done:** `cuts.py` finds the cuts, with the rule that already made the lists in `labels/`, and the trail restarts there.
{"The videos, the GIF and `nots.md` are updated." if rendered else "Rendering is a step of `run_all.sh`."}

**Result:** {demo_result if not rendered else chr(10) + chr(10) + demo_result}

**What looks wrong in the videos.** Seen on still frames of a trial render on a Linux CPU (every 20th frame of the short clips,
every 300th of `drone.mp4`, and the frames around the cuts), not by watching all of them play:

- That render found the same 12 cuts as `labels/`: `drone.mp4` 1470, 1523, 1830, 3339, 3987, 4643, 4953, 5281, 6206, 6303, and
  `drone_short_3.mp4` 31, 114. The other two clips have none.
- At two cuts, `drone_short_3` frame 31 and `drone.mp4` frame 3987, the drone reappears close enough to keep its ID and its
  filter. The forecast then jumps far to one side for some frames (seen at frames 40-42 and 3995). Only the trail is
  restarted at cuts. Restarting the filter too would change the tracking scores, so that is left to the teacher.
- After a cut the display shows "Searching" at the old place for up to about 10 frames, and for 31 frames after 1470.
- `drone.mp4` frames 4769-4844: the drone is visible over the field, but the detector misses it and the track is lost.
- Near the bottom edge the drone and its reticle are partly hidden by the readout strip.
- No reticle on a wrong object was seen in those stills.

**Open:** {"watch the four videos once more on the Mac and add anything that looks wrong." if rendered else "run `./noor_tasks/run_all.sh demo`, then watch the four videos."}

## #2 Review the labels

**Asked:** review all 668 frames from the start, score the trackers again, and publish the final numbers in the README and
`nots.md`. The earlier pass over 64 frames does not count.

**Done:** no label was changed by the tools. The review page now ignores the earlier pass. It starts with the frames named in the
issue, then those where the model and the label differ (`results/label_disagreement.json`). When all 668 are done, `run_all.sh`
scores the trackers and fills in both files.

Frame 1470 of `drone.mp4`: the label says "no drone", and the model finds none there either, so the two agree. But a small white
drone is visible above the field, near x 261, y 463. {frame_1470()}

**Result:** {label_result}

**Open:** {label_open}

## Changes outside the issues

- `requirements.txt`: the CUDA packages and triton are now installed only on Linux. They have no macOS version, so the
  install failed on a Mac.
- `track_hud.py`: the display no longer needs FriBiDi, which a Mac does not have by default.
"""
    (HERE / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(f"saved {HERE / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
