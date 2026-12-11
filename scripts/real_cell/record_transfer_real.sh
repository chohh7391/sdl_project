#!/usr/bin/env bash
# REAL-CELL scene only: plan and record Transfer trajectories for replay on the
# physical FR5. NEVER a source of paper numbers -- the paper's simulation is the
# unchanged scene run by scripts/rerun/. This writes OUTSIDE the paper's data
# directory and refuses a path inside it.
#
#   scripts/real_cell/record_transfer_real.sh ~/real_cell_runs/$(date +%Y%m%d) 0 1 2 3 4 5 6 7
#   scripts/real_cell/score_real_trajectories.py ~/real_cell_runs/<date>
#
# The scene, as measured on the rig (2026-09-23); override any value by
# exporting it before the call:
#   bench          13 mm below the robot base's reference plane
#   beaker         measures 54 mm across (60 at the rim band) x 70 mm (2026-12-04;
#                  50 on 2026-09-23), modelled 54 x 54 x 60 mm (tapered top),
#                  standing on a 50 mm box. WHERE is perception's only: there is
#                  no default position (SDL_LAYOUT_XY must name the beaker, as
#                  plan_remote.sh --perceive does; author, 2026-09-29)
#   flask          87 x 160 mm, on the balance pan at (0.520, 0.320)
#   balance        250 x 200 mm, pan top 90 mm, pan end facing the robot
#   grasp          level: 0-10 deg above horizontal
#   gripper        on the Magbot tool changer, 171.6 mm (SDL_GRIPPER_FLANGE_M,
#                  _RADIUS_M); a 15 mm adapter flange before 2026-12
#   after pouring  the beaker goes back on its box
#
# A third beaker, beaker3, joins as an OBSTACLE when SDL_LAYOUT_XY names it
# (round two's beakers A, B, C; plan_remote.sh --from/--to): on the riser bar if
# perception put it within the bar's footprint, else on the bench, with its tag
# plate at SDL_TAG_PLATES' beaker3 bearing. Any beaker other than "beaker" stands
# on whatever is under it: the pan, the riser, one of SDL_RISERS
# ("riser_NAME:cx,cy,dx,dy,h;...", round two's other risers), or the bench.
#
# SDL_PLACE_XY=x,y records round two's rearrangement step instead (task
# place_real, envs/place.py): "beaker" is picked off its riser and set down at x,y
# on the pan or one of SDL_RISERS; nothing is poured (plan_remote.sh --move).
#
# SDL_TARGET_VESSEL=beaker2 records the two-beaker variant of the same cell: the
# flask is replaced by a second beaker standing at the centre of the balance pan
# (SDL_SCALE_PAN_XY), and the task becomes transfer_real_beakers. Both beakers
# stand on tag mounts (hardware/tag_mount): 2 mm pads, and a plate beside each
# at the bearing SDL_TAG_PLATES gives.
#
# Why the rig differs from the paper's scene: the level side grasp puts the
# wrist body ~58 mm below the grasp point, so a vessel standing on the bench
# could only be grasped at its tapered rim; the box raises it past that.
# NOT set -u: /opt/ros/humble/setup.bash reads unbound variables.
set -o pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:?usage: $0 OUTDIR seed...}"; shift
[[ $# -gt 0 ]] || { echo "give at least one seed" >&2; exit 2; }
OUT="$(mkdir -p "$OUT" && cd "$OUT" && pwd)"
case "$OUT/" in "$ROOT/_2026__IEEE_Access/"*)
  echo "refusing to write real-cell runs under the paper's directory: $OUT" >&2; exit 3 ;; esac
mkdir -p "$OUT/logs"

source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-100}" RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SDL_GLASSWARE="${SDL_GLASSWARE:-real}"
# What the cell's AG-95 sits on: cuTAMP and the simulator both move the gripper
# out by SDL_GRIPPER_FLANGE_M (TAMP/cuTAMP/cutamp/robots/flange.py, isaacsim
# task.py _apply_gripper_flange), and the score reads it back from
# SCENE_ENV.txt. 0 is the bare asset.
#   until 2026-12   an adapter flange, about 15 mm (author, 2026-09-29): 0.015,
#                   no radius. Runs recorded then keep it in their SCENE_ENV.txt.
#   from 2026-12-02 the Magbot tool changer of round two. Its length comes from a
#                   touch-off: closed jaw tip on the bench, flange face 371.6 mm
#                   from it by FK. This model's AG-95 reaches 200.0 mm (finger-tip
#                   mesh, closed), so 371.6 - 200.0 = 171.6 mm. The radius makes
#                   cuTAMP cover the changer with spheres. 0.09 is a PLACEHOLDER
#                   until the changer's farthest point from the axis is measured
#                   (scripts/real_cell/fr5_stage1.config.yaml, tool_changer).
#   SDL_WRIST_CAMERA_MOUNT_DEG  the D435 wrist mount (hardware/fr5_d435_mount)
#                   clamped between the flange and the Magbot: its 4 mm ring moves
#                   the gripper out by that much more and cuTAMP covers its arm,
#                   stalk and camera with spheres. The value is the arm's azimuth
#                   about the flange axis, degrees from wrist3_link +x towards +y
#                   (90 = +y), and must match fr5_stage1.config.yaml's
#                   tool_changer.camera_mount_deg. Unset = no mount; not defaulted
#                   here, since the mount is on only when the author says it is.
#   from 2026-12-04 + the 6 mm ring of the D435 ring mount (hardware/d435_ring_mount),
#                   clamped between the flange and the Fairino adapter: 0.1716 + 0.006.
#                   Its camera lies inside the 0.09 radius the changer is covered by.
#   from 2026-12-06 0.103, measured by the author with a ruler: flange face to the
#                   AG-95's mounting face 103 mm, everything between included (ring,
#                   Fairino adapter, Magbot), and flange face to the closed jaw tip
#                   about 300 mm (this model: 103 + 200.0 = 303). The 12-02 touch-off
#                   was about 70 mm long: with 0.1776 the first real D grasp (run
#                   20261206-201613) stopped short of the beaker and closed on air.
export SDL_GRIPPER_FLANGE_M="${SDL_GRIPPER_FLANGE_M:-0.103}"
# The radius only switches the stack model on now: the measured boxes below replace
# its cylinder and the AG-95's body spheres (flange.py has the measurement and how the
# author's axes map to wrist3_link, confirmed 2026-12-08). With the 0.09 cylinder the
# planner found no side grasp of a vessel on the bare scale pan (0/1024); with the
# boxes, 454/1024 and B->C planned 4/4 (run 20261208-210000).
export SDL_GRIPPER_FLANGE_RADIUS_M="${SDL_GRIPPER_FLANGE_RADIUS_M:-0.09}"
export SDL_GRIPPER_STACK_BOX_M="${SDL_GRIPPER_STACK_BOX_M:--0.08,0.03,-0.06,0.09,0.15}"
export SDL_GRIPPER_BODY_BOX_M="${SDL_GRIPPER_BODY_BOX_M:--0.03,0.03,-0.05,0.05,0.15,0.236}"
# The gripper's turn about the tool axis on the stack (flange.py, task.py): the
# real AG-95 closes along wrist3_link y, the shared model's along x, so 90.
# Found 2026-12-06: the first real D grasp (run 20261206-201613 seed 2) closed
# with its jaws vertical where the plan's were level, and the author's photo
# shows the jaws across the wrist camera (hand-eye: wrist3 -x).
export SDL_GRIPPER_YAW_DEG="${SDL_GRIPPER_YAW_DEG:-90}"
# Side-grasp centre 10 mm out from the vessel axis, toward the gripper (cuTAMP
# samplers.py GRASP_STANDOFF_M). On the axis (0), the real AG-95 held beaker1 but
# "rather deep" (author, 2026-12-06, run 20261206-213310 seed 2); at 0.010 it
# held and the author found the depth good (run 20261206-220644 seed 2).
export SDL_GRASP_STANDOFF_M="${SDL_GRASP_STANDOFF_M:-0.010}"
export SDL_TABLE_Z_M="${SDL_TABLE_Z_M:--0.013}"
# Where the plan starts: the tool-change home in tool_rack.yaml, where the real
# arm stands after `tool_change.py change ... --home`, for every seed (isaacsim
# task.py _apply_home_arm). The paper's seeded homes are ±10° about a pose that,
# with the Magbot stack, holds the AG-95 6–58 mm from or into the bench: seed 0
# started 45 mm inside it and the simulated arm blew up (2026-12-04).
if [[ -z "${SDL_HOME_ARM:-}" ]]; then
  SDL_HOME_ARM="$(python3 -c 'import sys, yaml; print(",".join("%.6f" % v for v in yaml.safe_load(open(sys.argv[1]))["home"]))' \
    "$ROOT/scripts/real_cell/tool_rack.yaml")" || { echo "no home in tool_rack.yaml" >&2; exit 2; }
fi
export SDL_HOME_ARM
if [[ "${SDL_TARGET_VESSEL:-flask}" == beaker2 ]]; then
  # The two-beaker cell (author, 2026-09-29):
  #   beaker1  on a bar 200 mm along x, 70 mm along y and 70 mm tall, whose
  #            bottom centre is at base_link (0.354, -0.295, -0.013), anywhere on
  #            its top -- where, only perception says (SDL_LAYOUT_XY). The
  #            centre is beaker1 as perceived standing in the middle of the bar
  #            (author, 2026-10-02, after that morning's camera re-solve), 5.5 mm
  #            and 6.5 mm from the 2026-09-29 (0.36, -0.30).
  #   balance  square to the robot base, pan at its +x end: its long end, 140 mm
  #            from the pan, is towards -x (SDL_SCALE_BODY_BEARING_DEG=180)
  # Both beakers stand on the 2 mm pads of their tag mounts (hardware/tag_mount),
  # so the bar's and the balance's tops are 2 mm higher to the vessel than the
  # bare surfaces. The plates are placed by the simulator (SDL_TAG_PLATES).
  export SDL_BEAKER_RISER_M="${SDL_BEAKER_RISER_M:-0.072}"
  export SDL_BEAKER_RISER_XY_M="${SDL_BEAKER_RISER_XY_M:-0.200}"
  export SDL_BEAKER_RISER_Y_M="${SDL_BEAKER_RISER_Y_M:-0.070}"
  export SDL_RISER_XY="${SDL_RISER_XY:-0.354,-0.295}"
  export SDL_SCALE_TOP_M="${SDL_SCALE_TOP_M:-0.092}"
  export SDL_SCALE_BODY_BEARING_DEG="${SDL_SCALE_BODY_BEARING_DEG:-180}"
  # Round two (2026-12-04): the tool racks at the bench's +x edge, each one box
  # round the rack AND the tool hanging in it, 10 mm proud all round. From the
  # racks' STLs (hardware/ag95_rack, hardware/stir_tool: rack frame on the table
  # edge, base-aligned) placed at the taught docked axes in tool_rack.yaml:
  #   rack_ag95  AG-95 axis (0.7055, 0.3141); STL x -40..121 mm from the edge at
  #              0.658, y +-43, up to the plate 0.231 + the slave and adapter
  #   rack_stir  rod axis (0.6469, -0.3393); STL x -43..64 from the edge, the
  #              tool plate +-31 in y, up to the washer face 0.193
  # Set SDL_RACK_BOXES= (empty) for none.
  export SDL_RACK_BOXES="${SDL_RACK_BOXES-rack_ag95:0.6985,0.3141,0.1285,0.181,0.106,0.283;rack_stir:0.6675,-0.3393,0.0985,0.127,0.090,0.223}"
fi
export SDL_BEAKER_RISER_M="${SDL_BEAKER_RISER_M:-0.05}"
export SDL_GRASP_BETA_MIN_DEG="${SDL_GRASP_BETA_MIN_DEG:-0}" SDL_GRASP_BETA_MAX_DEG="${SDL_GRASP_BETA_MAX_DEG:-10}"
export SDL_GRASP_H_FRAC="${SDL_GRASP_H_FRAC:-0.0}"
export SDL_SCALE_PAN_XY="${SDL_SCALE_PAN_XY:-0.520,0.320}"
export SDL_TARGET_VESSEL="${SDL_TARGET_VESSEL:-flask}"
# The vessels are placed only where perception put them: no layout stands in.
need="beaker"; [[ "$SDL_TARGET_VESSEL" == beaker2 ]] && need="beaker beaker2"
for n in $need; do
  [[ ";${SDL_LAYOUT_XY:-};" =~ \;[[:space:]]*$n: ]] || {
    echo "SDL_LAYOUT_XY must give $n's perceived position ($n:X,Y); there is no default" >&2
    exit 2; }
done
case "$SDL_TARGET_VESSEL" in
  flask)   TASK=transfer_real ;;
  beaker2) TASK=transfer_real_beakers ;;
  *) echo "SDL_TARGET_VESSEL must be flask or beaker2, not $SDL_TARGET_VESSEL" >&2; exit 2 ;;
esac
# Round two's rearrangement step (envs/place.py): with SDL_PLACE_XY the run picks
# "beaker" off its riser and sets it down there instead of pouring. The two-beaker
# scene only: beaker2 and beaker3 are then obstacles, standing on what is under
# them (the pan, or a riser of SDL_RISERS).
if [[ -n "${SDL_PLACE_XY:-}" ]]; then
  [[ $TASK == transfer_real_beakers ]] || { echo "SDL_PLACE_XY needs SDL_TARGET_VESSEL=beaker2" >&2; exit 2; }
  TASK=place_real
fi
export TASK SDL_STATE_SOURCE=ground_truth PLAN_TIMEOUT="${PLAN_TIMEOUT:-300}"
export LOGDIR="$OUT/logs" CSV="$OUT/transfer_real.csv"
env | grep -E '^SDL_' | sort > "$OUT/SCENE_ENV.txt"
git -C "$ROOT" rev-parse HEAD > "$OUT/COMMIT"

for seed in "$@"; do
  [[ -s "$OUT/raw_seed${seed}.json" ]] && { echo "seed $seed: already recorded"; continue; }
  echo "=== seed $seed  $(date +%H:%M:%S)"
  python3 "$ROOT/scripts/trials/record_trajectory.py" \
    --out "$OUT/raw_seed${seed}.json" --seed "$seed" --tool fr5_ag95 \
    --seconds 900 --stop-after-idle 25 --start-timeout 600 > "$OUT/logs/recorder_${seed}.log" 2>&1 &
  REC=$!
  sleep 2
  bash "$ROOT/scripts/run_trials.sh" "$seed" > "$OUT/logs/run_seed${seed}.log" 2>&1
  # The trial is over: let the recorder flush, then stop it rather than wait it out.
  for _ in $(seq 1 40); do kill -0 "$REC" 2>/dev/null || break; sleep 1; done
  kill -TERM "$REC" 2>/dev/null; wait "$REC" 2>/dev/null
  tail -1 "$CSV" 2>/dev/null | cut -d, -f2,5,10,18
done
echo "=== done; score with: $ROOT/scripts/real_cell/score_real_trajectories.py $OUT"
