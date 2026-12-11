#!/usr/bin/env bash
# Plan one seed at a time and stop at the first plan good enough to run.
#
#   plan_until_good.sh LOG_PREFIX [--seeds "0 1 2 ..."] [--min-reach DEG] [--grams G|all]
#                      [--material M] [--no-pour] [--heading DEG [--heading-tol DEG]]
#                      -- PLAN_REMOTE_ARGS...   (no seeds after them)
#   e.g. plan_until_good.sh ~/real_cell_runs/abc_20261209/plan_bc_4 --grams all --material liquid -- \
#          --perceive --no-recover --wrist-lines W.txt --from beaker2 --to beaker3 \
#          --support 0.6,0.0 --support 0.45,0.05,0.047 --pan 0.37,0.31 --material liquid --grams all --posture-warn
#
# The author (2026-12-09): "8 seeds를 하는 건 너무 많은 거 아니야? ... 적절한 시드가 나오면 거기서
# 멈추고 바로 실행할 준비하는 게 좋을 것 같아." plan_remote.sh runs its seeds one after another
# (~2.3 min each) and scores them only at the end, so this calls it with ONE seed at a time:
#   1. plan_remote.sh PLAN_REMOTE_ARGS SEED            -> LOG_PREFIX_seedN.log
#   2. accepted? (its deliver/traj_realcell_seedN.csv exists)
#   3. ends at home (plan_home.py: the planned way home; the executor's MoveIt home is blind)
#   4. preview_plan.py --full --limit-margin 0.1 [--max-tilt 92 for --grams all]: no CONTACT with a camera or
#      its stand, and the pour's tilt about the lip reaches --min-reach (default: 92 for a
#      pour-all -- the author 12-09: B -> C at 90 deg did not empty B, "90도 이상으로 해서 1초
#      정도는 유지" -- else 60)
#   5. with --grams: check_replay.py BASE --transfer --grams G --material M --write-params
#      BASE.task_params.yaml (a pour-all drains to the controller's drain.end_tilt, 100 deg,
#      held there 3 s)
# --max-spout DEG (default 12 since 2026-12-10 05:2x, the author's call; 0 = off): a pour plan whose held beaker's spout sits further than this
# off the pour side is not GOOD. The author 2026-12-10: run_11's B -> C spout sat 16 deg off (~7 mm
# toward base +x) and the last of the pour ran down outside C on that side.
# --heading DEG sets the pour's heading (where the fingertips point at the pour, base_link deg) for
# the planner (SDL_POUR_HEADING_DEG, +- --heading-tol, default 10) and turns the planner's own
# tilt-reach filter off unless SDL_POUR_MIN_REACH_DEG is set (it is pessimistic; the preview of
# step 4 judges the reach). 2026-12-09, no side cameras, A on D's box, B on the pan, C on the
# 47 mm support at (0.45, 0.05): A -> B 30 g --heading -32 planned 3/3, B -> C all --heading -95
# 4/4 at 92 deg; without a heading B -> C tilted 34-72 deg.
# Prints `GOOD BASE` on its last line, or exits 1 when no seed passed. No prompts; it moves
# nothing (planning on rci-pc, previews here).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
die() { echo "plan_until_good: $*" >&2; exit 2; }

prefix="${1:?LOG_PREFIX}"; shift
seeds="0 1 2 3 4 5 6 7 8 9 10 11"; min_reach=""; grams=""; material="liquid"; pour=1; heading=""; heading_tol=10; max_spout=12
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds) seeds="${2:?}"; shift 2 ;;
    --min-reach) min_reach="${2:?}"; shift 2 ;;
    --grams) grams="${2:?}"; shift 2 ;;
    --material) material="${2:?}"; shift 2 ;;
    --no-pour) pour=0; shift ;;   # a --move plan: no tilt reach or spout to judge
    --heading) heading="${2:?}"; shift 2 ;;
    --max-spout) max_spout="${2:?}"; shift 2 ;;   # deg; 0 = do not judge the spout
    --heading-tol) heading_tol="${2:?}"; shift 2 ;;
    --) shift; break ;;
    *) die "unknown option $1 (plan_remote.sh's arguments go after --)" ;;
  esac
done
[[ $# -gt 0 ]] || die "no plan_remote.sh arguments after --"
pr_args=("$@")
if [[ -n "$heading" ]]; then
  export SDL_POUR_HEADING_DEG="$heading" SDL_POUR_HEADING_TOL_DEG="$heading_tol"
  export SDL_POUR_MIN_REACH_DEG="${SDL_POUR_MIN_REACH_DEG-0}"
fi
tilt_args=(); [[ "$grams" == all ]] && tilt_args=(--max-tilt 92 --drain)
[[ -n "$min_reach" ]] || { [[ "$grams" == all ]] && min_reach=92 || min_reach=60; }
mkdir -p "$(dirname "$prefix")"
summary="${prefix}.summary.txt"
echo "# $(date +%FT%T) plan_until_good: seeds [$seeds], min reach $min_reach deg, grams '${grams:-none}'${heading:+, pour heading $heading +- $heading_tol deg (planner reach filter ${SDL_POUR_MIN_REACH_DEG})}" >> "$summary"

for seed in $seeds; do
  log="${prefix}_seed${seed}.log"
  echo "=== $(date +%T) seed $seed"
  "$HERE/plan_remote.sh" "${pr_args[@]}" "$seed" > "$log" 2>&1 < /dev/null
  code=$?
  run="$(grep -oE 'run [0-9]{8}-[0-9]{6}' "$log" | head -1 | cut -d' ' -f2)"
  verdict="$(grep -E "^$seed +" "$log" | tail -1 | grep -oE 'ACCEPT|REJECT.*' | head -1)"
  base="$HOME/real_cell_runs/$run/deliver/traj_realcell_seed$seed"
  if [[ -z "$run" || ! -f "$base.csv" ]]; then
    why="$(grep -E 'GO_HOME_REQUIRED|RuntimeError|plan_remote:|REJECT' "$log" | tail -1 | cut -c1-160)"
    echo "    seed $seed: no plan (exit $code; ${verdict:-${why:-see $log}})" | tee -a "$summary"
    continue
  fi
  if why="$(cd "$HERE" && python3 -c "import sys, plan_home; r = plan_home.refusal(sys.argv[1]); print(r or ''); sys.exit(1 if r else 0)" "$base")"; then :; else
    echo "    seed $seed ($run): $why" | tee -a "$summary"; continue
  fi
  pv="${prefix}_seed${seed}.preview.txt"
  python3 "$HERE/preview_plan.py" --full --limit-margin 0.1 "${tilt_args[@]}" "$base.csv" > "$pv" 2>&1
  reach="$(grep -oE 'tilt about the lip reaches [0-9]+' "$pv" | head -1 | grep -oE '[0-9]+$')"
  contact="$(grep -E 'CONTACT' "$pv" | sed 's/^ *//' | head -2 | tr '\n' ' ' | cut -c1-160)"
  spout="$(grep -oE "tag plate \(planned at [-+0-9]+ deg\) sits [-+0-9]+ deg from the fingertips" "$pv" | head -1 \
           | grep -oE 'sits [-+0-9]+' | grep -oE '[-+0-9]+$')"
  spout_off=""; [[ -n "$spout" ]] && spout_off="$(python3 -c "import sys; d=(float(sys.argv[1])+90+180)%360-180; print('%.0f' % abs(d))" "$spout")"
  line="seed $seed ($run): reach ${reach:-?} deg, spout ${spout_off:-?} deg off the pour side${contact:+, $contact}"
  if [[ -n "$contact" ]]; then echo "    $line -> no (contact)" | tee -a "$summary"; continue; fi
  if [[ "$pour" == 1 && "$max_spout" != 0 && -n "$spout_off" ]] && [[ "$spout_off" -gt "$max_spout" ]]; then
    echo "    $line -> no (spout > $max_spout)" | tee -a "$summary"; continue; fi
  if [[ "$pour" == 1 ]] && [[ -z "$reach" || "$reach" -lt "$min_reach" ]]; then echo "    $line -> no (reach < $min_reach)" | tee -a "$summary"; continue; fi
  echo "    $line -> GOOD" | tee -a "$summary"
  if [[ -n "$grams" ]]; then
    params="$base.task_params.yaml"
    python3 "$HERE/check_replay.py" "$base" --transfer --grams "$grams" --material "$material" \
        --write-params "$params" > "${prefix}_seed${seed}.check.log" 2>&1 \
      || { echo "    check_replay failed (see ${prefix}_seed${seed}.check.log)" | tee -a "$summary"; continue; }
    echo "    task_params: $params" | tee -a "$summary"
  fi
  echo "GOOD $base" | tee -a "$summary"
  exit 0
done
echo "    no seed of [$seeds] passed" | tee -a "$summary"
exit 1
