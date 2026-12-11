#!/usr/bin/env bash
# Measure each vessel with the wrist camera alone, parked over it, then optionally go home.
#
#   wrist_survey.sh OUT_FILE NAME=WAYPOINT [NAME=WAYPOINT ...] [--home]
#   e.g. wrist_survey.sh ~/real_cell_runs/abc_20261209/wrist_r01.txt \
#          beaker2=survey_r4c3 beaker3=survey_r0c3 beaker1=survey_r3c0 --home
#
# Author 2026-12-09: "그냥 wrist camera로 A, B, C 위치를 다 파악하고 나서 시작하는 게 낫겠다" --
# until the side cameras are raised for the filmed runs, every vessel is measured from above.
# For each NAME=WAYPOINT, in the order given: look_at.py WAYPOINT (MoveIt joint move to a waypoint
# of the recovery sweep table, collision-checked), then, with the arm still,
#   measure_vessels.py NAME --camera wrist --min-margin RECOVERY_MIN_MARGIN (55)
# and the line `NAME X Y Z BEARING` goes to OUT_FILE (with a comment of where and when).
# --home ends with tool_change.py home. plan_remote.sh --wrist-lines OUT_FILE then plans on them.
#
# Waypoints (2026-12-09, offline FK of the hand-eye camera; check on the real image):
#   beaker2 on the pan (0.38, 0.32)        survey_r4c3   (read 12-09, tag at the frame's top)
#   beaker3 at the stir spot (0.60, 0.00)  survey_r0c3   (tag ~mid-frame, 0.55 m)
#   beaker1 on D's box (0.34, -0.29)       survey_r3c0   (tag ~mid-frame; r5c0 read it 12-07)
#
# IT MOVES THE ARM: run it only after the author's go, asked right before it. No prompts.
# Stops at the first waypoint it cannot reach or vessel it cannot read (the arm stays there).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
die() { echo "wrist_survey: $*" >&2; exit 1; }
[[ $# -ge 2 ]] || die "usage: wrist_survey.sh OUT_FILE NAME=WAYPOINT ... [--home]"
out="$1"; shift
pairs=() home=0
for a in "$@"; do
  case "$a" in
    --home) home=1 ;;
    beaker[123]=*) pairs+=("$a") ;;
    *) die "not NAME=WAYPOINT: $a" ;;
  esac
done
[[ ${#pairs[@]} -gt 0 ]] || die "no NAME=WAYPOINT given"
mkdir -p "$(dirname "$out")"
log="${out%.txt}.log"
: > "$out.part"
for p in "${pairs[@]}"; do
  n="${p%%=*}" wp="${p#*=}"
  echo "=== $(date +%T) to $wp for $n"
  # look_at.py aborts on exit (rclpy teardown, code 134) after a good move; judge by its output
  python3 -u "$HERE/look_at.py" "$wp" >> "$log" 2>&1
  grep -q "^arrived at $wp" <(tail -n 20 "$log") || die "did not reach $wp (see $log)"
  echo "    arrived; measuring $n with the wrist camera"
  line=""
  for try in 1 2 3; do
    line="$(python3 "$HERE/measure_vessels.py" "$n" --camera wrist \
              --min-margin "${RECOVERY_MIN_MARGIN:-55}" 2>> "$log" | grep "^$n ")" && break
    echo "    try $try: no steady wrist pose of $n yet"
  done
  [[ -n "$line" ]] || die "the wrist camera did not read $n from $wp (arm left there; see $log)"
  echo "    $line"
  printf '# %s %s from %s\n%s\n' "$(date +%FT%T)" "$n" "$wp" "$line" >> "$out.part"
done
mv "$out.part" "$out"
echo "=== wrote $out"
if [[ $home == 1 ]]; then
  echo "=== $(date +%T) home"
  python3 -u "$HERE/tool_change.py" home >> "$log" 2>&1 || die "tool_change.py home failed (see $log)"
  echo "    home"
fi
