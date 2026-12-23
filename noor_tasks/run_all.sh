#!/bin/bash
# Do all five tasks (issues #2 to #6) end to end on a Mac. See noor_tasks/SUMMARY.md for the results.
#
#   ./noor_tasks/run_all.sh                 everything
#   ./noor_tasks/run_all.sh labels summary  only these steps
#
# Steps: setup tests simulator camera demo labels summary
# CAMERA=1 uses another camera, DEVICE=cpu another place for the detector, PYTHON=... another Python.
# Results are committed on the current branch, one commit per issue. Nothing is ever pushed.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

OUT=noor_tasks/results
PY=noor_tasks/.venv/bin/python
CLIPS="drone_short_1 drone_short_2 drone_short_3 drone"
GIF_LIMIT=2300000  # bytes, issue #3
CAMERA=${CAMERA:-0}
STEP=start
export PYTORCH_ENABLE_MPS_FALLBACK=1  # the few operations Apple's GPU lacks run on the CPU

say() { printf '\n=== %s\n' "$*"; }
die() { trap - ERR; printf '\nSTOPPED in step "%s": %s\n' "$STEP" "$*" >&2; exit 1; }
trap 'die "the command on line $LINENO failed: $BASH_COMMAND"' ERR

commit() {  # commit "message" path...: commits just these paths, if they changed
    local message=$1; shift
    git add -- "$@"
    if git diff --cached --quiet -- "$@"; then echo "nothing new to commit"; return; fi
    git commit -q -m "$message" -- "$@"
    echo "committed: $message"
}

check() {
    [ "$(git branch --show-current)" = noor-all-tasks ] || die "switch to the branch first: git switch noor-all-tasks"
    [ -d noor_tasks/.venv ] || [ "$STEP" = setup ] || die "run ./noor_tasks/run_all.sh setup first"
    if [ -z "${DEVICE:-}" ] && [ -x "$PY" ] && [ "$STEP" != setup ]; then
        DEVICE=$("$PY" -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cpu")')
    fi
}

setup() {
    say "Setup"
    if [ "$(uname -s)" = Darwin ]; then
        [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || die "PyTorch 2.14 needs macOS 14 or later"
        [ "$(uname -m)" = arm64 ] || die "PyTorch 2.14 needs Apple Silicon, and a Terminal that is not run with Rosetta"
    fi
    command -v ffmpeg >/dev/null || die "ffmpeg is missing. Install it with: brew install ffmpeg"
    if [ ! -x "$PY" ]; then
        local python=${PYTHON:-} p
        for p in python3.12 python3.13 python3.14 python3; do
            [ -n "$python" ] && break
            if command -v $p >/dev/null && $p -c 'import sys; sys.exit(not (3, 12) <= sys.version_info < (3, 15))'; then
                python=$p
            fi
        done
        [ -n "$python" ] || die "Python 3.12 or later is missing. Install it with: brew install python@3.12"
        "$python" -m venv noor_tasks/.venv
    fi
    "$PY" -m pip install --quiet --disable-pip-version-check -r requirements.txt \
        || die "requirements.txt could not be installed; the reason is above"
    "$PY" - > $OUT/machine.txt <<'PYTHON'
import platform, torch
system = f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.system()
where = "mps (Apple GPU)" if torch.backends.mps.is_available() else "cpu"
print(f"{system}, {platform.machine()}, Python {platform.python_version()}, PyTorch {torch.__version__}, detector on {where}")
PYTHON
    cat $OUT/machine.txt
}

tests() {
    say "Issue #4: unit tests"
    "$PY" -m unittest 2>&1 | tee $OUT/tests.txt
}

simulator() {
    say "Issue #5: pan/tilt simulator (about a minute)"
    "$PY" -m noor_tasks.simulate_gimbal
    commit "Rerun the simulator on this machine (#5)" $OUT/simulator.csv $OUT/simulator_errors.csv $OUT/simulator.png
}

camera() {
    say "Issue #6: camera $CAMERA for 30 seconds, picture not saved"
    echo "If macOS asks, allow Terminal to use the camera."
    # A first run without permission fails while macOS is still asking, so offer to try again.
    until "$PY" track_hud.py --source "$CAMERA" --seconds 30 --no-video --device "$DEVICE" 2>&1 | tee $OUT/camera_log.txt; do
        [ -t 0 ] || die "the camera did not work; the reason is above"
        read -r -p "The camera did not work. Fix it and press Enter to try again, or type s to stop: " answer
        [ -z "$answer" ] || die "the camera did not work; the reason is above"
    done
    tr '\r' '\n' < $OUT/camera_log.txt | grep -E '^(measured|[0-9]+ frames)' > $OUT/camera.txt \
        || die "the camera run ended before anything was measured"
    rm $OUT/camera_log.txt
    commit "Add the measured frame rate of the Mac camera (#6)" $OUT/camera.txt $OUT/machine.txt
}

make_gif() {  # the same 6 seconds of the clip as before, with as many colours as fit under the limit
    local colors
    for colors in 256 192 128 96 64 48 32; do
        ffmpeg -y -loglevel error -ss 1.53 -t 6 -i results/drone_short_1_hud.mp4 -filter_complex \
            "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=$colors:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
            $OUT/hud_demo.gif
        if [ "$(wc -c < $OUT/hud_demo.gif)" -le $GIF_LIMIT ]; then
            mv $OUT/hud_demo.gif docs/media/hud_demo.gif
            echo "docs/media/hud_demo.gif: $(wc -c < docs/media/hud_demo.gif | tr -d ' ') bytes, $colors colours"
            return
        fi
    done
    rm $OUT/hud_demo.gif
    die "the GIF does not fit in $GIF_LIMIT bytes even with 32 colours"
}

demo() {
    say "Issue #3: render the four demo videos (the long one has 7,201 frames)"
    local clip files=()
    for clip in $CLIPS; do
        echo "--- $clip"
        "$PY" track_hud.py --source "videos/$clip.mp4" --device "$DEVICE" 2>&1 | tee "$OUT/render_$clip.txt"
        grep -q '^saved ' "$OUT/render_$clip.txt" || die "$clip was not finished"
        files+=("results/${clip}_hud.mp4" "results/${clip}_hud_pointing.csv" "$OUT/render_$clip.txt")
    done
    make_gif
    "$PY" -m noor_tasks.update_docs demo
    commit "Fix #3: Re-render the demo videos and the README GIF with the distance tracker" \
        "${files[@]}" docs/media/hud_demo.gif nots.md $OUT/machine.txt
}

labels() {
    say "Issue #2: review the labels"
    [ -f results/label_disagreement.json ] || "$PY" label_videos.py compare --device "$DEVICE"
    echo "The review page opens in the browser. First come the frames named in issue #2, then those where the model and"
    echo "the label differ. Every decision is saved at once. When you are done, or want a break, press Ctrl+C here."
    trap : INT  # Ctrl+C ends the review, not this script
    "$PY" label_videos.py review
    trap - INT
    local reviewed
    reviewed=$("$PY" -c 'from evaluate_tracking import review_status as s; print(*s())')
    set -- $reviewed
    if [ "$1" -lt "$2" ]; then
        echo "$1 of $2 labels reviewed. Your decisions are saved. Go on later with: ./noor_tasks/run_all.sh labels summary"
        return
    fi
    echo "all $2 labels reviewed; scoring the three trackers on six clips, which takes a while"
    "$PY" evaluate_tracking.py --device "$DEVICE" 2>&1 | tee $OUT/evaluation.txt
    "$PY" -m noor_tasks.update_docs tracking
    commit "Fix #2: Review all labels and publish the final tracking numbers" \
        labels results/tracking_eval.csv README.md nots.md $OUT/evaluation.txt
}

summary() {
    say "Summary"
    "$PY" -m noor_tasks.write_summary
    commit "Update the summary of the five tasks" noor_tasks/SUMMARY.md $OUT/tests.txt $OUT/machine.txt
}

for STEP in ${@:-setup tests simulator camera demo labels summary}; do
    case $STEP in
        setup|tests|simulator|camera|demo|labels|summary) check; $STEP ;;
        *) die "unknown step. Steps are: setup tests simulator camera demo labels summary" ;;
    esac
done
say "Finished. See noor_tasks/SUMMARY.md. Nothing was pushed."
