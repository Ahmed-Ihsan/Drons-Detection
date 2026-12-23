"""Bring README.md and nots.md in line with finished work. Every number is read from a results file.

    python -m noor_tasks.update_docs demo      # after the demo videos and the GIF were rendered
    python -m noor_tasks.update_docs tracking  # after all labels were reviewed and evaluate_tracking.py ran
"""

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent.parent
TRACKERS = {"distance": "Distance tracker", "botsort_drone": "BoT-SORT", "bytetrack_drone": "ByteTrack"}
BLOCK = re.compile(r"<!-- tracking:start -->\n.*?<!-- tracking:end -->\n", re.S)
HEADLINE = re.compile(r"On the drone in \*\*.*?<!-- on-drone -->")

README_BLOCK = """<!-- tracking:start -->
Scored on {frames} labelled frames from four clips, all checked by a person, with detector confidence 0.1. "On the
drone" means the followed target is within one drone size (at least 10 px) of the label.

| Tracker | On the drone | Same, `drone_short_3.mp4` | ID changes within a shot |
|---|---|---|---|
{rows}

False alarms are the main weakness. On two clips with no drone, the distance tracker still follows a target in
{street}% (`street-traffic.mp4`) and {person}% (`person-bicycle-car.mp4`) of frames, because every training image
contains a drone. The tracker cannot fix that; negative training images can.
<!-- tracking:end -->
"""

NOTES_BLOCK = """<!-- tracking:start -->
## النتائج (نهائية، بعد مراجعة التعليم كله)

| المتتبع | على الدرون، كل الفيديوهات | على الدرون، `drone_short_3` | تغيّر الهوية داخل اللقطة |
|---|---|---|---|
{rows}

- الأرقام على {frames} إطارًا راجعها إنسان، ومصدرها `results/tracking_eval.csv`.
- الإنذارات الكاذبة بلا درون: {street}% في `street-traffic` و{person}% في `person-bicycle-car`. حلها صور سلبية في التدريب.
<!-- tracking:end -->
"""


def replace_once(pattern, text, new):
    text, n = pattern.subn(lambda _: new, text)
    if n != 1:
        raise SystemExit(f"error: expected one place for {pattern.pattern!r}, found {n}")
    return text


def remove_todo(notes, word):
    """Drop the numbered item containing `word` from the remaining work, and renumber the rest."""
    head, title, todo = notes.partition("## المتبقي\n")
    items = re.split(r"(?m)^\d+\. ", todo)
    kept = [i for i in items[1:] if word not in i]
    return head + title + items[0] + "".join(f"{n}. {i}" for n, i in enumerate(kept, 1))


def tracking_docs(readme, notes, rows, frames):
    """rows: results/tracking_eval.csv as dicts; frames: how many labels a person has reviewed."""
    cell = {(r["tracker"], r["video"]): r for r in rows}

    table = "\n".join(f"| {name} | {cell[t, 'all']['on_target_pct']}% | {cell[t, 'drone_short_3']['on_target_pct']}% "
                      f"| {cell[t, 'all']['id_changes']} |" for t, name in TRACKERS.items())

    values = {"frames": frames, "rows": table,
              "street": cell["distance", "street-traffic"]["false_alarm_pct"],
              "person": cell["distance", "person-bicycle-car"]["false_alarm_pct"]}
    best = cell["distance", "all"]
    readme = replace_once(BLOCK, readme, README_BLOCK.format(**values))
    readme = replace_once(HEADLINE, readme, f"On the drone in **{best['on_target_pct']}%** of the "
                                            f"{best['labelled_visible']} labelled frames that show it<!-- on-drone -->")
    notes = replace_once(BLOCK, notes, NOTES_BLOCK.format(**values))
    return readme, remove_todo(notes, "مراجعة التعليم")


def main():
    readme, notes = HERE / "README.md", HERE / "nots.md"
    if sys.argv[1:] == ["demo"]:
        notes.write_text(remove_todo(notes.read_text(encoding="utf-8"), "_hud.mp4"), encoding="utf-8")
    elif sys.argv[1:] == ["tracking"]:
        from evaluate_tracking import review_status
        done, total = review_status()
        if done < total:
            raise SystemExit(f"error: only {done} of {total} labels are reviewed; the README keeps its draft numbers")
        with open(HERE / "results" / "tracking_eval.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        new = tracking_docs(readme.read_text(encoding="utf-8"), notes.read_text(encoding="utf-8"), rows, total)
        readme.write_text(new[0], encoding="utf-8")
        notes.write_text(new[1], encoding="utf-8")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
