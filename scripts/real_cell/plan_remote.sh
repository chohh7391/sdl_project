#!/usr/bin/env bash
# Plan real-cell Transfer trajectories on a REMOTE GPU machine over SSH (e.g. over
# Tailscale), bring the accepted ones back, and replay one on the FR5 attached to
# THIS machine.
#
#   scripts/real_cell/plan_remote.sh --perceive --pan 0.520,0.320 0 1 2 3
#   scripts/real_cell/plan_remote.sh --perceive --beakers --material liquid --grams 20 4
#   scripts/real_cell/plan_remote.sh --attach 20260929-141203     # re-join after the ssh dropped
#   scripts/real_cell/plan_remote.sh --fetch  20260929-141203     # a finished run: copy + check only
#   add --replay to also launch the replay here (the cell's sdl_beaker_transfer,
#   or sdl_trajectory_replay). Nothing asks before the arm
#   moves (the author, 2026-09-29); --confirm brings the yes/N prompts back.
#   --use-seed N replays seed N instead of the best-scored one; it has to be one
#   of the accepted seeds (e.g. when the best one passes close to a camera).
#   --grasp-only replays only the plan's grasp of beaker1 (task sdl_grasp_trial:
#   reach, close, check the jaws stopped on it, open, back off, home), for a
#   perception-to-grasp trial series; no --material is needed.
#   --measure-only perceives (and recovers, with --recover) and stops there:
#   no planning. Run after a --grasp-only replay it measures where the jaws
#   left beaker1.
#   --repeat N pours N times at the pour start, one trial after another, for a
#   pour's statistics; each pour after the first waits for the operator's go:
#   scripts/real_cell/next_trial.sh (ros2 topic pub --once /real_cell/trial_go).
#
# What runs where:
#   remote  record_transfer_real.sh (headless Isaac Sim + tamp_server, one trial
#           per seed) -> score_real_trajectories.py --export. Detached from the
#           ssh session, so a dropped connection does not kill a 15-minute batch.
#   local   copy deliver/ back, check every meta was planned against the positions
#           given here, write the cell layout the replay gate reads and the task's
#           task_params file, and print (or run) the replay launch. The tasks are
#           ros2_cell_ws's (sdl_cell_tasks), run through the core's task manager.
#
# Scene (base_link metres). WHERE THE BEAKERS ARE comes from perception only
# (--perceive, required): no option or default gives a beaker's position.
#   --pan X,Y       the balance pan centre the target stands on (--flask is the same)
#                                                                            -> SDL_SCALE_PAN_XY
#   --beakers       the two-beaker cell: a second beaker, beaker2, stands at the
#                   centre of the pan instead of the flask   -> SDL_TARGET_VESSEL=beaker2
#                   beaker2 is planned, and poured into, where it was perceived. It
#                   may stand anywhere on the 130 mm pan with all of its 54 mm on
#                   it: within BEAKER2_ON_PAN_M (default 0.038) of the pan centre
#                   along x and along y.
#   The rim the pouring controller pours into is derived, never given: two-beaker
#   cell, beaker2's PERCEIVED bottom centre raised by its height (BEAKER2_HEIGHT_M,
#   0.070); flask cell, the pan centre at the flask's measured rim height
#   (FLASK_RIM_Z_M, 0.180, measured 2026-09-23). The controller has no receiver of
#   its own: a pour goal without one is refused. beaker1's perceived bottom centre
#   is the replay's grasp marker (replay_pour_grasp_marker).
#   --from D --to E round two's three beakers (beaker1/2/3 = A/B/C, tags 0/1/2,
#                   sdl_cell_tasks three_beakers.yaml): pour from D into E; the
#                   third beaker is an obstacle where perception put it. D is the
#                   planner's "beaker" (it must stand on the riser bar), E its
#                   "beaker2" (on the balance pan), the third its "beaker3" (on
#                   the bar or the bench). Implies --beakers; the pose node must
#                   run on three_beakers.yaml (PN64: perception_nuc.launch.py).
#                   The replay pours from D: relay its pose as held_beaker,
#                     ros2 run sdl_cell_tasks held_vessel_relay --ros-args -p source:=D
#   --no-third      round two's final cell (author, 2026-12-08): beakers A and B only
#                   (beaker1, beaker2). With --from/--to or --move, nothing else is
#                   perceived or planned around: no beaker3, no obstacle beaker.
#   --move NAME --place X,Y
#                   round two's rearrangement step (envs/place.py, task place_real):
#                   pick NAME (beaker1/2/3; the planner's "beaker") and set it down
#                   with its centre at X,Y, on the balance pan or on a riser; the
#                   other two stay put as obstacles (planner beaker2, beaker3, in
#                   name order). Nothing is poured (no --material); the replay is
#                   the recorded trajectory (sdl_trajectory_replay). Implies
#                   --risers. scripts/real_cell/blocking_rule.py says when to move
#                   what (case B: O out of D's way; case C: E onto the scale).
#                   The move picks from ABOVE (author 2026-12-07), with neither jaw on
#                   the spout: SDL_TOP_GRASP=beaker and SDL_SPOUT_CLEAR_DEG=15 (author
#                   2026-12-08; the spout is on every beaker's tag -x, i.e. its plate
#                   bearing +90 deg, cutamp/samplers.py). Either can be overridden.
#   --risers        round two's supports: every beaker that is neither on the bar
#                   (SDL_RISER_XY, SDL_BEAKER_RISER_XY_M x _Y_M) nor on the pan stands
#                   on its own RISER_SIDE_M (0.080) square riser of the bar's height
#                   (SDL_BEAKER_RISER_M), centred under it, and so does --place's
#                   spot when it is off the pan -> SDL_RISERS. The AG-95's level
#                   side grasp cannot reach a beaker on the bare bench, so every
#                   beaker it picks or sets down is on one (WORKFLOW.md D1).
#   --support X,Y[,H]
#                   (repeat) an 80 x 80 support standing at X,Y (where point_at.py put
#                   it), H tall [m] (default SDL_BEAKER_RISER_M, the bar's height; the
#                   stir spot's support has a ~10 mm foam pad on it since 2026-12-09:
#                   --support 0.45,0.05,0.047). A beaker or --place spot on it stands on the support where
#                   it really is, not on one centred under the beaker; a support with
#                   nothing on it is still an obstacle (riser_emptyN). Give every
#                   support in the cell, so an empty one is not left out of the plan
#                   (case A beside B/C's supports; C's E support after E moved).
#                   A beaker over a support's edge is refused. Implies --risers.
#   --plate1 DEG, --plate2 DEG
#                   two-beaker cell: the bearing (base frame, from the vessel's
#                   axis) of each beaker's tag-mount plate, an obstacle beside
#                   its base -> SDL_TAG_PLATES. Unset: straight away from the robot.
#   --perceive      measure beaker1 and beaker2, with their plate bearings, with
#                   THIS machine's standing cameras, side_1 and side_2 fused by the
#                   pose node (running on sdl_cell_tasks' pour_beakers.yaml).
#                   A beaker neither can see -- occluded, or out of view -- is
#                   found by OCCLUSION RECOVERY: sdl_occlusion_recovery
#                   rasters the wrist camera over the bench (the arm moves; asked
#                   first) while measure_vessels.py --latch catches the pose.
#   --no-recover    fail instead of recovering
#   --assume NAME=X,Y,Z,BEARING   (repeat for each vessel; TEST ONLY) stands in for
#                   --perceive with the line measure_vessels.py would print: centre
#                   X,Y and bottom Z in base_link m, plate bearing in deg. For trying
#                   the plan -> fetch -> offline replay check without the cameras
#                   (author, 2026-12-04, PN64 not connected). The run says ASSUMED in
#                   its REQUEST.env and status, and --replay is refused: nothing moves
#                   on positions nobody measured.
#   --posture-warn  accept a plan whose held posture is past held_posture_envelope.json
#                   (the scorer prints how far, -> SDL_SCORE_POSTURE=warn). The envelope
#                   comes from the 15 mm adapter's plans; with the Magbot stack every
#                   plan of 2026-12-04 left it (j2/j3/j5 0.1-0.5 rad). The author's call
#                   that day: allow it, check the path in RViz, replay step by step.
#   --recover NAME  re-measure NAME (beaker1, beaker2) by occlusion recovery even
#                   though the standing cameras -- or the pose node's HELD pose, kept
#                   while nothing moved the vessel -- report it: e.g. when side_1 and
#                   side_2 disagree on it and only one of them is publishing. Repeatable.
#   Only the vessels being recovered are swept for (a subset of CELL_SWEEP), and
#   only poses the wrist camera itself measured count (measure_vessels.py --camera
#   wrist, decode margin >= RECOVERY_MIN_MARGIN, the sweep table's 55).
#   --wrist NAME    measure NAME with the wrist camera alone, from where the arm stands
#                   NOW (it does not move the arm): park the arm over NAME first
#                   (look_at.py, asked for), then plan. Only poses the wrist itself
#                   measured count (--camera wrist, margin >= RECOVERY_MIN_MARGIN).
#                   For a vessel the side cameras misread (2026-12-09: beaker2 on the
#                   pan read 18 mm high and 23 mm off in y by side_1 + side_2; the
#                   wrist put it at the pan's height). Recorded as WRIST=NAME in
#                   REQUEST.env. Repeatable.
#   --wrist-lines FILE  take the vessels in FILE from it: lines `NAME X Y Z BEARING` that
#                   wrist_survey.sh wrote, each measured by the wrist camera alone with the
#                   arm parked over that vessel (author 2026-12-09: "wrist camera로 A, B, C
#                   위치를 다 파악하고 나서 시작"). Refused when FILE is older than
#                   WRIST_MAX_AGE_S (default 1800 s): a vessel may have been moved since.
#                   Recorded as WRIST=NAMES and WRIST_LINES=FILE in REQUEST.env.
# Omitted positions take record_transfer_real.sh's defaults, and the check below
# compares against those.
#
# Pour, for --replay: the recorded pour is handed to the pouring controller,
# which pours by weight on the balance:
#   --material liquid|granular   -> replay_pour_material (granular rolls on j6 with taps)
#   --grams G                    -> replay_pour_grams
#   --grams all                  -> pour everything out, no scale (Pour.action MODE_ALL;
#                                round two's B -> C, author 2026-12-08): the receiver
#                                need not be on the pan, and the poured vessel may
#                                stand ON the pan -- it is then planned on a box the
#                                pan's size and height (SDL_RISER_XY = the pan) and put
#                                back there
#   --flow-index F               -> replay_pour_flow_index, 0 (water, dry sugar) .. 1
#   --pour-timeout S             -> replay_pour_timeout: the pour goal's timeout, and
#                                how long the task waits for it (0/unset: the
#                                controller's, 120 s liquid, 300 s granular). A
#                                thick liquid needs more: syrup at flow_index 1
#                                took 70 s for 10 g (2026-10-03)
# Without --material the recorded pour is replayed as recorded, weighing nothing.
# With --material (or --grasp-only) the recorded pour never runs on the arm, so the
# scorer does not reject a plan for its simulated pour's peak tilt (--min-tilt 0,
# -> SDL_SCORE_MIN_TILT=0; the author, 2026-12-06). With --material the scorer judges
# the pour the controller will make instead (--controller-pour, SDL_SCORE_CONTROLLER_POUR=1;
# the author, 2026-12-08): the align from the plan's pour start to the rim, no longer
# than the real pours that delivered; the lip error of the plan's own tilt is shown only.
#   --home-via moveit|direct     how the arm is taken to the recording's start pose,
#                                and to home at the start of a recovery sweep:
#                                moveit (default, collision-checked) needs
#                                bringup_real_moveit; direct is a straight joint move
# Before anything moves, check_replay.py builds the replay tree offline, so a
# layout mismatch or a pour that cannot be handed over is refused up front.
#
# Env:
#   SDL_PLAN_HOST    ssh destination (default 100.95.230.128; set User in ~/.ssh/config).
#                    rcilab-3007 (RTX 5090; ~/.ssh/config, through rci-pc) plans the same
#                    tree: SDL_PLAN_HOST=rcilab-3007 (2026-12-10)
#   ~/.sdl_plan_env  on the remote, if there: sourced before the run starts, for a planner
#                    host whose setup is not rci-pc's. rcilab-3007 (Ubuntu 24.04, no
#                    /opt/ros/humble) activates its conda env sdl there (RoboStack Humble,
#                    py3.12) and sets ROS_HUMBLE_SETUP and CONDA_BASE for run_tamp.sh.
#   SDL_PLAN_ROOT    the sdl_project checkout on the remote; relative = under its $HOME
#                    (default sdl_ws/src/sdl_project)
#   REAL_CELL_RUNS   runs directory on BOTH sides; relative = under $HOME (default real_cell_runs)
#   CELL_WS          local overlay workspace with the cell's packages, built on the core
#                    (default: this checkout's ros2_cell_ws; its setup.bash brings the core's)
#   REPLAY_ARGS      extra launch args for the replay, e.g. "replay_speed_scale:=0.2"
#   BEAKER2_ON_PAN_M how far beaker2's centre may sit off the pan centre, along x
#                    and along y (0.038: pan half-width 65 mm less the beaker's 27)
#   BEAKER2_HEIGHT_M beaker2's height, bottom to rim (0.070)
#   FLASK_RIM_Z_M    the flask cell's rim height (0.180)
#   CELL_TABLE, CELL_SWEEP the pose node's object table and the recovery raster
#                    (default: sdl_cell_tasks' config/perception/pour_beakers.yaml,
#                    config/sweep/fr5_bench_beakers.yaml)
#   RECOVERY_WAIT_S  longest a recovery may take (360)
#   RECOVERY_MIN_MARGIN  the wrist's decode margin a recovered pose needs (55)
#   RECOVERY_DWELL_S  how long the wrist holds still at each sweep viewpoint (the table's 1.5)
#   ALLOW_COMMIT_MISMATCH=1   plan on a remote checkout that is not this HEAD
# Forwarded to the remote when set here: SDL_TABLE_Z_M SDL_BEAKER_RISER_M
#   SDL_BEAKER_RISER_XY_M SDL_BEAKER_RISER_Y_M SDL_RISER_XY SDL_SCALE_TOP_M
#   SDL_SCALE_BODY_BEARING_DEG SDL_GRIPPER_FLANGE_M SDL_GRIPPER_FLANGE_RADIUS_M
#   SDL_WRIST_CAMERA_MOUNT_DEG SDL_GRIPPER_YAW_DEG SDL_GRASP_BETA_MIN_DEG SDL_GRASP_BETA_MAX_DEG
#   SDL_GRASP_H_FRAC SDL_GRASP_STANDOFF_M PLAN_TIMEOUT PLAN_BUDGET_S
#   CUDA_VISIBLE_DEVICES
#   SDL_SCORE_PLATE_ON_PAN (deg): the scorer's --plate-on-pan, the bearing a moved beaker's tag
#   plate should end at on the pan (default -90). Two-beaker runs (2026-12-08) use -60 with
#   SDL_SCORE_PLATE_TOL 105: any bearing a side camera reads on the pan (cam_vis.py).
#   SDL_SCORE_PLATE_TOL (deg): the scorer's --plate-tol for a place onto the pan (default 30,
#   the author's -90 +- 30 of 2026-12-06; 40 passes case C's -51..-57, both side cams read them)
#   SDL_PAN_SUPPORT_M (m, --risers): the vessel the step picks off the pan stands on an
#   80 x 80 support this tall set on the pan, and is put back on it (2026-12-08: B -> C;
#   on the bare pan the balance body blocked every level side grasp). 0/unset = no support.
#   SDL_DIAG_PICK=1 [SDL_DIAG_PICK_SHIFTS] (cutamp particle_initialization): log what blocks
#   the first pick's grasps.
#   PLAN_BUDGET_S (s, run_trials.sh): keep restarting the planner until a plan or the budget,
#   instead of three attempts; keep it under PLAN_TIMEOUT (300 here).
#
# Real-cell only, like record_transfer_real.sh: never a source of paper numbers.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOST="${SDL_PLAN_HOST:-100.95.230.128}"
ROOT_R="${SDL_PLAN_ROOT:-sdl_ws/src/sdl_project}"
RUNS="${REAL_CELL_RUNS:-real_cell_runs}"
CELL_WS="${CELL_WS:-$ROOT/ros2_cell_ws}"
CELL_TP="$CELL_WS/src/sdl_cell_tasks/config"
CELL_TABLE="${CELL_TABLE:-$CELL_TP/perception/pour_beakers.yaml}"    # the pose node's table
CELL_SWEEP="${CELL_SWEEP:-$CELL_TP/sweep/fr5_bench_beakers.yaml}"    # the recovery raster
# Planned vs. requested position: both are the same numbers passed through the
# scene, so anything beyond rounding means the request did not reach the planner.
MATCH_TOL_M=0.002
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)

q() { printf '%q ' "$@"; }
rpath() { case "$1" in /*) echo "$1" ;; *) echo "\$HOME/$1" ;; esac; }  # expanded remotely
# The stage this script is at, for monitor.sh's rviz status line (RUNS/STATUS),
# written whole and renamed so the monitor never reads half a line.
LOCAL_RUNS="$(eval echo "$(rpath "$RUNS")")"
status() {
  mkdir -p "$LOCAL_RUNS" && printf '%s  %s\n' "$(date +%H:%M:%S)" "$*" > "$LOCAL_RUNS/STATUS.tmp" \
    && mv -f "$LOCAL_RUNS/STATUS.tmp" "$LOCAL_RUNS/STATUS"
}
die() { echo "plan_remote: $*" >&2; status "STOPPED: ${1%%$'\n'*}"; exit 1; }

BEAKER="" BEAKER_Z="" FLASK="" BEAKER2="" BEAKER2_Z="" RECEIVER="" GRASP_MARKER=""
PLATE1="" PLATE2="" PLATE3="" BEAKER3="" TARGET=flask PERCEIVE=0 FROM="" TO="" OTHER=""
MATERIAL="" GRAMS="" FLOW="" POUR_TIMEOUT="" HOME_VIA=moveit RECOVER=1 POSTURE_WARN=0 ASSUME=()
MODE=new STAMP="" REPLAY=0 YES=1 SEEDS=() FORCE_RECOVER=() WRIST=() WRIST_LINES= USE_SEED= REPEAT=1 GRASP_ONLY=0 MEASURE_ONLY=0
MOVE="" PLACE="" RISERS=0 SUPPORTS=() NO_THIRD=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --beaker|--beaker1|--beaker2|--receiver)
                die "$1: a beaker's position comes from perception only (--perceive)" ;;
    --flask|--pan)      FLASK="${2:?$1 X,Y}"; shift 2 ;;
    --beakers)  TARGET=beaker2; shift ;;
    --no-third) NO_THIRD=1; shift ;;
    --from)     FROM="${2:?--from beaker1|beaker2|beaker3}"; TARGET=beaker2; shift 2 ;;
    --to)       TO="${2:?--to beaker1|beaker2|beaker3}"; TARGET=beaker2; shift 2 ;;
    --plate1)   PLATE1="${2:?--plate1 DEG}"; TARGET=beaker2; shift 2 ;;
    --plate2)   PLATE2="${2:?--plate2 DEG}"; TARGET=beaker2; shift 2 ;;
    --perceive) PERCEIVE=1; shift ;;
    --move)     MOVE="${2:?--move beaker1|beaker2|beaker3}"; TARGET=beaker2; RISERS=1; shift 2 ;;
    --place)    PLACE="${2:?--place X,Y}"; shift 2 ;;
    --risers)   RISERS=1; shift ;;
    --support)  SUPPORTS+=("${2:?--support X,Y[,H]}"); RISERS=1; shift 2
                [[ ${SUPPORTS[-1]} =~ ^-?[0-9.]+,-?[0-9.]+(,[0-9.]+)?$ ]] || die "--support must be X,Y or X,Y,H in metres: ${SUPPORTS[-1]}" ;;
    --assume)   ASSUME+=("${2:?--assume NAME=X,Y,Z,BEARING}"); shift 2 ;;
    --no-recover) RECOVER=0; shift ;;
    --posture-warn) POSTURE_WARN=1; shift ;;
    --recover)  FORCE_RECOVER+=("${2:?--recover beaker1|beaker2}"); shift 2 ;;
    --wrist)    WRIST+=("${2:?--wrist beaker1|beaker2|beaker3}"); shift 2 ;;
    --wrist-lines) WRIST_LINES="$(readlink -f "${2:?--wrist-lines FILE}")"; shift 2
                [[ -f "$WRIST_LINES" ]] || die "--wrist-lines: no file $2" ;;
    --material) MATERIAL="${2:?--material liquid|granular}"; shift 2 ;;
    --grams)    GRAMS="${2:?--grams G}"; shift 2 ;;
    --flow-index) FLOW="${2:?--flow-index F}"; shift 2 ;;
    --pour-timeout) POUR_TIMEOUT="${2:?--pour-timeout S}"; shift 2
                [[ $POUR_TIMEOUT =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--pour-timeout must be seconds: $POUR_TIMEOUT" ;;
    --home-via) HOME_VIA="${2:?--home-via moveit|direct}"; shift 2
                [[ $HOME_VIA == moveit || $HOME_VIA == direct ]] || die "--home-via must be moveit or direct" ;;
    --attach) MODE=attach STAMP="${2:?--attach RUN_ID}"; shift 2 ;;
    --fetch)  MODE=fetch  STAMP="${2:?--fetch RUN_ID}"; shift 2 ;;
    --replay) REPLAY=1; shift ;;
    --grasp-only) GRASP_ONLY=1; shift ;;
    --measure-only) MEASURE_ONLY=1; shift ;;
    --repeat)   REPEAT="${2:?--repeat N}"; shift 2
                [[ $REPEAT =~ ^[1-9][0-9]*$ ]] || die "--repeat must be a whole number of pours, 1 or more: $REPEAT" ;;
    --use-seed) USE_SEED="${2:?--use-seed N}"; shift 2
                [[ $USE_SEED =~ ^[0-9]+$ ]] || die "--use-seed must be an integer: $USE_SEED" ;;
    --yes)    YES=1; shift ;;
    --confirm) YES=0; shift ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) [[ "$1" =~ ^[0-9]+$ ]] || die "seed must be an integer: $1"; SEEDS+=("$1"); shift ;;
  esac
done
case "$MATERIAL" in
  "") [[ -z "$GRAMS$FLOW" ]] || die "--grams/--flow-index need --material liquid|granular" ;;
  liquid|granular)
    [[ $GRAMS == all ]] || python3 -c "import sys; sys.exit(not float(sys.argv[1]) > 0)" "$GRAMS" 2>/dev/null \
      || die "--material needs --grams G > 0, or --grams all" ;;
  *) die "--material must be liquid or granular (the pouring controller knows no other): $MATERIAL" ;;
esac
[[ -z "$FLOW" ]] || python3 -c "import sys; sys.exit(not 0 <= float(sys.argv[1]) <= 1)" "$FLOW" 2>/dev/null \
  || die "--flow-index must be in 0..1"

if [[ -n "$MOVE$PLACE" ]]; then
  [[ -n "$MOVE" && -n "$PLACE" ]] || die "--move and --place go together"
  [[ $MOVE =~ ^beaker[123]$ ]] || die "--move names beaker1, beaker2 or beaker3, not $MOVE"
  [[ $PLACE =~ ^-?[0-9.]+,-?[0-9.]+$ ]] || die "--place must be X,Y in metres: $PLACE"
  [[ -z "$FROM$TO" ]] || die "--move picks one beaker and sets it down; --from/--to pour (one step at a time)"
  [[ -z "$MATERIAL" && $GRASP_ONLY == 0 && $REPEAT == 1 ]] \
    || die "--move pours nothing (no --material, --grasp-only, --repeat)"
  # The planner moves "beaker"; the other two keep their places as beaker2 and
  # beaker3 (name order), through the same mapping a pour's --from/--to use.
  FROM="$MOVE"
  for v in beaker1 beaker2 beaker3; do
    [[ $v == "$MOVE" ]] && continue
    if [[ -z "$TO" ]]; then TO=$v; fi
  done
fi
if [[ -n "$FROM$TO" ]]; then
  [[ -n "$FROM" && -n "$TO" ]] || die "--from and --to go together"
  for v in "$FROM" "$TO"; do
    [[ $v =~ ^beaker[123]$ ]] || die "--from/--to name beaker1, beaker2 or beaker3, not $v"
  done
  [[ "$FROM" != "$TO" ]] || die "--from and --to are the same beaker ($FROM)"
  for v in beaker1 beaker2 beaker3; do [[ $v == "$FROM" || $v == "$TO" ]] || OTHER=$v; done
  if [[ $NO_THIRD == 1 ]]; then
    [[ $OTHER == beaker3 ]] || die "--no-third: the cell has beaker1 and beaker2 only, not $FROM/$TO"
    OTHER=""
  fi
  CELL_TABLE="${CELL_TABLE_THREE:-$CELL_TP/perception/three_beakers.yaml}"
  if [[ -n "$MOVE" ]]; then
    echo "=== move $MOVE (planner: beaker) to ($PLACE); $TO (beaker2)${OTHER:+ and $OTHER (beaker3)} stay${OTHER:-s} put"
  elif [[ -z "$OTHER" ]]; then
    echo "=== two beakers (--no-third): pour from $FROM (planner: beaker) into $TO (beaker2)"
  else
    echo "=== three beakers: pour from $FROM (planner: beaker) into $TO (beaker2); $OTHER is an obstacle (beaker3)"
  fi
fi
if [[ ${#ASSUME[@]} -gt 0 ]]; then
  [[ $MODE == new ]] || die "--assume plans a new run; --attach/--fetch take the positions their run recorded"
  [[ $PERCEIVE == 0 ]] || die "--assume stands in for --perceive: give one or the other"
  [[ $REPLAY == 0 ]] || die "--assume: these positions were assumed, not perceived; nothing moves on them (no --replay)"
  [[ $MEASURE_ONLY == 0 ]] || die "--assume measures nothing (no --measure-only)"
  ASSUMED_LINES=""
  for a in "${ASSUME[@]}"; do
    [[ $a =~ ^(beaker[123])=(-?[0-9.]+),(-?[0-9.]+),(-?[0-9.]+),(-?[0-9.]+)$ ]] \
      || die "--assume wants NAME=X,Y,Z,BEARING (NAME beaker1|beaker2|beaker3), got $a"
    ASSUMED_LINES+="${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} ${BASH_REMATCH[4]} ${BASH_REMATCH[5]}"$'\n'
  done
  PERCEIVE=1 RECOVER=0
fi
if [[ $MODE == new && $PERCEIVE == 1 ]]; then
  names=(beaker1); [[ $TARGET == beaker2 ]] && names+=(beaker2)
  [[ -n "$FROM" ]] && { names=(beaker1 beaker2); [[ $NO_THIRD == 1 ]] || names+=(beaker3); }
  ros_env() { set +u; source /opt/ros/humble/setup.bash && source "$CELL_WS/install/setup.bash"; }
  if [[ -n "${ASSUMED_LINES:-}" ]]; then
    echo "=== ASSUMED positions for ${names[*]} (a test: nothing was perceived, nothing will move):"
    status "ASSUMED positions (test, no cameras) for ${names[*]}"
    measured="$ASSUMED_LINES"
    printf 'name x y z_bottom plate_deg\n%s' "$ASSUMED_LINES" | sed 's/^/    /'
  elif [[ -n "$WRIST_LINES" ]] && ! (for n in "${names[@]}"; do grep -qE "^$n " "$WRIST_LINES" || exit 1; done); then
    die "--wrist-lines $WRIST_LINES has no line for some of ${names[*]}"
  elif [[ -n "$WRIST_LINES" ]]; then
    # Every vessel from the wrist survey: the standing cameras are not asked (the author,
    # 2026-12-09: perceive with the wrist camera only until side_1/2 are remounted up high).
    echo "=== standing cameras not used: ${names[*]} all from the wrist survey $WRIST_LINES"
    status "wrist survey only for ${names[*]}"
    measured=""
  else
  echo "=== perceiving ${names[*]} with the standing cameras (side_1 + side_2, fused)"
  status "perceiving ${names[*]} with side_1 + side_2 (fused)"
  # Up to PERCEIVE_TRIES 4-s windows until every vessel is reported: a side_1 tag TF that comes
  # late drops a sample to side_2 alone, ~2 cm off, and one window's spread then refuses the vessel
  # (2026-12-10 run_14: beaker1 refused on 3 seeds out of 4; a second window passes).
  for try in $(seq 1 "${PERCEIVE_TRIES:-4}"); do
    measured="$(ros_env && python3 "$ROOT/scripts/real_cell/measure_vessels.py" "${names[@]}")"
    all=1; for n in "${names[@]}"; do grep -q "^$n " <<< "$measured" || all=0; done
    [[ $all == 1 ]] && break
    echo "=== perceive try $try: $(grep -cE '^[a-z]' <<< "$measured")/${#names[@]} reported; again"
  done
  fi
  if [[ -n "$WRIST_LINES" ]]; then
    [[ -z "${ASSUMED_LINES:-}" ]] || die "--wrist-lines: not with --assume"
    age=$(( $(date +%s) - $(stat -c %Y "$WRIST_LINES") ))
    (( age <= ${WRIST_MAX_AGE_S:-1800} )) \
      || die "--wrist-lines $WRIST_LINES is ${age} s old (> ${WRIST_MAX_AGE_S:-1800} s): survey again"
    while read -r n x y z b rest; do
      [[ " ${names[*]} " == *" $n "* ]] || continue
      [[ -n "$b" ]] || die "--wrist-lines: short line for $n in $WRIST_LINES"
      echo "=== $n by the wrist camera ($WRIST_LINES, ${age} s old): $n $x $y $z $b" \
           "(standing cameras: $(grep "^$n " <<< "$measured" || echo none))"
      measured="$(grep -v "^$n " <<< "$measured")"$'\n'"$n $x $y $z $b"
      WRIST+=("$n")
    done < <(grep -E '^beaker[123] ' "$WRIST_LINES")
  fi
  for n in "${WRIST[@]}"; do
    [[ -n "$WRIST_LINES" ]] && grep -qE "^$n " "$WRIST_LINES" && continue
    [[ -z "${ASSUMED_LINES:-}" ]] || die "--wrist $n: not with --assume"
    [[ " ${names[*]} " == *" $n "* ]] || die "--wrist $n: not a vessel of this cell (${names[*]})"
    # The arm stays where it is: the wrist camera must already see n (look_at.py).
    wline="$(ros_env && python3 "$ROOT/scripts/real_cell/measure_vessels.py" "$n" \
        --camera wrist --min-margin "${RECOVERY_MIN_MARGIN:-55}" | grep "^$n ")" \
      || die "--wrist $n: the wrist camera did not measure $n from where the arm stands"
    echo "=== $n by the wrist camera alone: $wline (standing cameras: $(grep "^$n " <<< "$measured" || echo none))"
    measured="$(grep -v "^$n " <<< "$measured")"$'\n'"$wline"
  done
  missing=()
  for n in "${names[@]}"; do grep -q "^$n " <<< "$measured" || missing+=("$n"); done
  for n in "${FORCE_RECOVER[@]}"; do
    [[ " ${names[*]} " == *" $n "* ]] || die "--recover $n: not a vessel of this cell (${names[*]})"
    if grep -q "^$n " <<< "$measured"; then
      echo "=== $n: $(grep "^$n " <<< "$measured") from the standing cameras (or held); re-measuring it (--recover)"
      measured="$(grep -v "^$n " <<< "$measured")"
      missing+=("$n")
    fi
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    # Occluded, or out of both standing cameras' view: the wrist camera goes and
    # looks (sdl_occlusion_recovery), on the pose node already
    # running, while measure_vessels latches each vessel the moment the wrist
    # holds it in view. This MOVES THE ARM.
    [[ $RECOVER == 1 ]] || die "not perceived: ${missing[*]} (and --no-recover was given)"
    echo "=== to recover with the wrist camera: ${missing[*]}"
    status "occlusion recovery: the wrist camera looks for ${missing[*]}"
    if [[ $YES != 1 ]]; then
      [[ -t 0 ]] || die "occlusion recovery moves the arm; run interactively or pass --yes"
      echo "The arm will move: to its home pose ($HOME_VIA), then a raster over"
      echo "the bench with the tool ~0.55 m up and the wrist camera looking down, then home."
      read -r -p "Area clear, e-stop in reach? [yes/N] " ans
      [[ "$ans" == yes ]] || die "occlusion recovery not confirmed; nothing moved"
    fi
    mkdir -p "$LOCAL_RUNS/live_logs"
    rstamp="$(date +%Y%m%d-%H%M%S)"
    rlog="$LOCAL_RUNS/live_logs/recovery_$rstamp.log"
    rout="$(mktemp)"
    # Sweep only for the vessels being recovered: the raster ends once they are
    # found, and it does not go looking for a vessel that is already measured.
    rsweep="$LOCAL_RUNS/live_logs/sweep_$rstamp.yaml"
    # RECOVERY_DWELL_S (default: the table's own dwell_sec) holds the wrist still
    # longer at each viewpoint. The raster, its order and its gates are unchanged.
    # On PN64 the arm's /tf arrives 0.6-1.8 s behind the wrist image while the arm
    # settles, so a 1.5 s dwell ended before any lookup at an image stamp could
    # succeed (12-07: tag 0 seen at 17 of 38 viewpoints, every one no_tf).
    # A vessel the table has no sweep for gets the first sweep's waypoints: the
    # raster searches an area and is the same for every object (fr5_bench_beakers.yaml).
    python3 - "$CELL_SWEEP" "$rsweep" "${RECOVERY_DWELL_S:-}" "${missing[@]}" <<'PY' || die "could not write the recovery's sweep table"
import copy, sys, yaml
src, dst, dwell, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
table = yaml.safe_load(open(src))
have = {s.get("object"): s for s in table["sweeps"]}
if not table["sweeps"]:
    sys.exit("the sweep table %s has no sweeps" % src)
sweeps = []
for n in names:
    s = copy.deepcopy(have.get(n) or table["sweeps"][0])
    if n not in have:
        print("=== the sweep table has no sweep for %s: using %s's raster" % (n, s["object"]), file=sys.stderr)
    s["object"] = n
    sweeps.append(s)
table["sweeps"] = sweeps
if dwell:
    table.setdefault("defaults", {})["dwell_sec"] = float(dwell)
yaml.safe_dump(table, open(dst, "w"), sort_keys=False)
PY
    (ros_env && exec python3 "$ROOT/scripts/real_cell/measure_vessels.py" "${missing[@]}" \
        --latch --seconds "${RECOVERY_WAIT_S:-360}" \
        --camera wrist --min-margin "${RECOVERY_MIN_MARGIN:-55}") > "$rout" 2>> "$rlog" &
    mpid=$!
    # The recovery's task_params: that sweep table, on the pose node's own table.
    rparams="$LOCAL_RUNS/live_logs/recovery_$rstamp.task_params.yaml"
    printf 'sweep_config: %s\nvessel_table: %s\n' "$rsweep" "$CELL_TABLE" > "$rparams" \
      || die "could not write the recovery's task_params"
    (ros_env && exec timeout "${RECOVERY_WAIT_S:-360}" ros2 launch cho_task_manager \
        run_task_manager.launch.py task:=sdl_occlusion_recovery robot_type:=fr5 \
        "task_params:=$rparams" "home_via:=$HOME_VIA") >> "$rlog" 2>&1
    echo "recovery tree: $(grep -a -o 'Task finished with status: [A-Za-z.]*' "$rlog" | tail -1)" \
      "(log $rlog)"
    for _ in $(seq 1 10); do kill -0 "$mpid" 2>/dev/null || break; sleep 1; done
    kill "$mpid" 2>/dev/null; wait "$mpid" 2>/dev/null
    grep -a -E '^(beaker1|beaker2|beaker3): ' "$rlog" | tail -6
    measured="$measured"$'\n'"$(cat "$rout")"; rm -f "$rout"
    for n in "${missing[@]}"; do
      grep -q "^$n " <<< "$measured" || die "occlusion recovery did not find $n either (see $rlog)"
    done
  fi
  # Roles: the planner pours from "beaker" into "beaker2", past "beaker3". The
  # two-beaker cell is beaker1 -> beaker2; --from/--to choose among three.
  src="${FROM:-beaker1}" dst="${TO:-beaker2}"
  while read -r name x y z bearing; do
    case "$name" in
      "$src")   BEAKER="$x,$y"; BEAKER_Z="$z"; [[ -n "$PLATE1" ]] || PLATE1="$bearing" ;;
      "$dst")   BEAKER2="$x,$y"; BEAKER2_Z="$z"; [[ -n "$PLATE2" ]] || PLATE2="$bearing" ;;
      "$OTHER") BEAKER3="$x,$y"; [[ -n "$PLATE3" ]] || PLATE3="$bearing" ;;
    esac
  done <<< "$(grep -E '^beaker[123] ' <<< "$measured")"
fi
if [[ $MEASURE_ONLY == 1 ]]; then
  [[ $PERCEIVE == 1 ]] || die "--measure-only measures: give --perceive"
  echo "=== measured: ${src} ${BEAKER:-not seen} z ${BEAKER_Z:--} plate ${PLATE1:--} deg;" \
       "${dst} ${BEAKER2:-not seen} z ${BEAKER2_Z:--} plate ${PLATE2:--} deg" \
       "${OTHER:+; $OTHER ${BEAKER3:-not seen} plate ${PLATE3:--} deg}"
  status "measured, not planned (--measure-only)"
  exit 0
fi
if [[ $MODE == new ]]; then
  [[ $PERCEIVE == 1 ]] || die "the beakers' positions come from perception only: use --perceive"
  [[ -n "$BEAKER" ]] || die "${FROM:-beaker1} was not perceived; nothing stands in for it"
  [[ $TARGET != beaker2 || -n "$BEAKER2" ]] || die "${TO:-beaker2} was not perceived; nothing stands in for it"
  [[ -z "$OTHER" || -n "$BEAKER3" ]] || die "$OTHER was not perceived; an obstacle is planned only where it is seen"
  # The replay grasps beaker1 where it was perceived, and measures the grasp there.
  GRASP_MARKER="$BEAKER,$BEAKER_Z"
fi
for v in "$BEAKER" "$FLASK" "$BEAKER2" "$BEAKER3"; do
  [[ -z "$v" || "$v" =~ ^-?[0-9.]+,-?[0-9.]+$ ]] || die "position must be X,Y in metres: $v"
done
for v in "$PLATE1" "$PLATE2" "$PLATE3"; do
  [[ -z "$v" || "$v" =~ ^-?[0-9.]+$ ]] || die "a plate bearing is degrees: $v"
done
plates=""
[[ -n "$PLATE1" ]] && plates="beaker:$PLATE1"
[[ -n "$PLATE2" ]] && plates="${plates:+$plates;}beaker2:$PLATE2"
[[ -n "$PLATE3" && -n "$BEAKER3" ]] && plates="${plates:+$plates;}beaker3:$PLATE3"
PAN="${FLASK:-0.520,0.320}"   # record_transfer_real.sh's default pan
if [[ -n "$BEAKER2" && -z "$MOVE" && $GRAMS != all ]]; then
  # beaker2 is planned, and poured into, where it was perceived. It only has to
  # stand on the pan -- the balance weighs the pour -- which is square to the
  # robot base (SDL_SCALE_BODY_BEARING_DEG=180), so the pan's edges run along x
  # and y. A pose off the pan is a tag turned on its plate (220 mm out) or a
  # beaker that is not on the balance, and neither is poured into.
  python3 -c '
import sys
b = [float(v) for v in sys.argv[1].split(",")]; p = [float(v) for v in sys.argv[2].split(",")]
lim = float(sys.argv[3]); dx, dy = b[0] - p[0], b[1] - p[1]
print("beaker2 at (%.4f, %.4f): %+.1f / %+.1f mm from the pan centre (%.4f, %.4f) along x / y; "
      "on the pan within %.0f mm" % (b[0], b[1], dx * 1e3, dy * 1e3, p[0], p[1], lim * 1e3))
sys.exit(abs(dx) > lim or abs(dy) > lim)' "$BEAKER2" "$PAN" "${BEAKER2_ON_PAN_M:-0.038}" \
    || die "beaker2 is not standing on the balance pan (or its tag is turned on its plate)"
fi
# Where the pour goes: the receiver's rim centre, which the pouring controller
# takes from the goal and has no default for.
if [[ $MODE != new ]]; then
  # A re-joined run grasps and pours where it was planned to: the perceived
  # positions its request recorded.
  req="$(eval echo "$(rpath "$RUNS/$STAMP")")/REQUEST.env"
  RECEIVER="$(sed -n 's/^RECEIVER_RIM=//p' "$req" 2>/dev/null)"
  GRASP_MARKER="$(sed -n 's/^GRASP_MARKER=//p' "$req" 2>/dev/null)"
  grep -q '^SDL_TARGET_VESSEL=beaker2$' "$req" 2>/dev/null && TARGET=beaker2
fi
if [[ -n "$MATERIAL" && -z "$RECEIVER" ]]; then
  if [[ $TARGET == beaker2 ]]; then
    [[ -n "$BEAKER2" && -n "$BEAKER2_Z" ]] || die "the pour needs beaker2's rim, and only perception gives it
  (--perceive; for a re-joined run, its REQUEST.env RECEIVER_RIM)"
    RECEIVER="$(python3 -c 'import sys; x, y = sys.argv[1].split(","); z = float(sys.argv[2]) + float(sys.argv[3])
print("%.4f,%.4f,%.4f" % (float(x), float(y), z))' "$BEAKER2" "$BEAKER2_Z" "${BEAKER2_HEIGHT_M:-0.070}")"
    echo "pour into beaker2's rim at ($RECEIVER): perceived base z=$BEAKER2_Z + ${BEAKER2_HEIGHT_M:-0.070} m"
  else
    RECEIVER="$PAN,${FLASK_RIM_Z_M:-0.180}"
    echo "pour into the flask's rim at ($RECEIVER): the pan centre at the measured rim height"
  fi
fi
[[ -z "$RECEIVER" || "$RECEIVER" =~ ^-?[0-9.]+,-?[0-9.]+,-?[0-9.]+$ ]] \
  || die "the receiver rim must be X,Y,Z in metres: $RECEIVER"
[[ -z "$GRASP_MARKER" || "$GRASP_MARKER" =~ ^-?[0-9.]+,-?[0-9.]+,-?[0-9.]+$ ]] \
  || die "beaker1's grasp marker must be X,Y,Z in metres: $GRASP_MARKER"

# --- reach the planner ---------------------------------------------------------
"${SSH[@]}" "$HOST" true 2>/dev/null || die "cannot ssh to $HOST without a password.
  tailscale status          # is this machine on the tailnet, and is $HOST online?
  ssh-copy-id <user>@$HOST  # once, so BatchMode ssh works (then set User in ~/.ssh/config)"

if [[ $MODE == new ]]; then
  [[ ${#SEEDS[@]} -gt 0 ]] || die "give at least one seed"
  here="$(git -C "$ROOT" rev-parse HEAD)"
  there="$("${SSH[@]}" "$HOST" "git -C $(rpath "$ROOT_R") rev-parse HEAD" 2>/dev/null)" \
    || die "no sdl_project checkout at $ROOT_R on $HOST (set SDL_PLAN_ROOT)"
  if [[ "$here" != "$there" ]]; then
    msg="remote checkout is at ${there:0:9}, this one at ${here:0:9}. The trajectory
  depends on the planner, URDF and scene code, so plan with the code you replay with:
  git push, then on $HOST: git -C $ROOT_R pull"
    [[ "${ALLOW_COMMIT_MISMATCH:-0}" == 1 ]] && echo "WARNING: $msg" >&2 || die "$msg"
  fi
  dirty="$("${SSH[@]}" "$HOST" "git -C $(rpath "$ROOT_R") status --porcelain --untracked-files=no")"
  [[ -z "$dirty" ]] || echo "WARNING: the remote checkout has uncommitted changes:
$dirty" >&2
  "${SSH[@]}" "$HOST" "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader" \
    2>/dev/null | sed 's/^/remote GPU: /'

  envs=()
  layout=""
  [[ -n "$BEAKER" ]] && layout="beaker:$BEAKER"
  [[ -n "$BEAKER2" ]] && layout="${layout:+$layout;}beaker2:$BEAKER2"
  [[ -n "$BEAKER3" ]] && layout="${layout:+$layout;}beaker3:$BEAKER3"
  [[ -n "$layout" ]] && envs+=("SDL_LAYOUT_XY=$layout")
  [[ -n "$FLASK" ]] && envs+=("SDL_SCALE_PAN_XY=$FLASK")
  [[ $TARGET == beaker2 ]] && envs+=("SDL_TARGET_VESSEL=beaker2")
  [[ -n "$plates" ]] && envs+=("SDL_TAG_PLATES=$plates")
  [[ $POSTURE_WARN == 1 ]] && envs+=("SDL_SCORE_POSTURE=warn")
  if [[ $RISERS == 1 ]]; then
    # Round two's supports (see --risers): computed here, from the positions the
    # planner is given, so the simulator and the planner stand every beaker on
    # the same box. The bar keeps record_transfer_real.sh's two-beaker defaults
    # unless they are set.
    riser_env="$(python3 - "$PAN" "$PLACE" "${BEAKER:-}" "${BEAKER2:-}" "${BEAKER3:-}" "$FROM" "$TO" "$OTHER" \
        "${SDL_RISER_XY:-0.354,-0.295}" "${SDL_BEAKER_RISER_XY_M:-0.200}" "${SDL_BEAKER_RISER_Y_M:-0.070}" \
        "${SDL_BEAKER_RISER_M:-0.072}" "${RISER_SIDE_M:-0.080}" "${FROM:-beaker1}" "$(IFS=';'; echo "${SUPPORTS[*]}")" \
        "${SDL_SCALE_TOP_M:-0.092}" "${SDL_PAN_SUPPORT_M:-0}" <<'PY'
import sys
pan, place, b1, b2, b3, n1, n2, n3, bar, bar_x, bar_y, h, side, picked_name, declared, top = sys.argv[1:17]
pan_support = float(sys.argv[17])  # SDL_PAN_SUPPORT_M: a support on the pan under the picked vessel
xy = lambda s: tuple(float(v) for v in s.split(","))
R = 0.027                       # the beaker's radius (54 mm)
PAN_HALF = 0.065                # 130 mm pan
bar, bar_x, bar_y, h, side = xy(bar), float(bar_x), float(bar_y), float(h), float(side)
def on(c, hx, hy, p):
    return abs(p[0] - c[0]) <= hx - R and abs(p[1] - c[1]) <= hy - R
def touches(c, hx, hy, p):
    return abs(p[0] - c[0]) < hx + R and abs(p[1] - c[1]) < hy + R
spots = [(n, xy(p)) for n, p in ((n1, b1), (n2, b2), (n3, b3)) if p]
if place:
    spots.append(("place", xy(place)))
# --support: supports that really stand in the cell, where they were put, and how tall
# (X,Y,H; X,Y stands at the bar's height h).
declared_h = [float(s.split(",")[2]) if s.count(",") == 2 else None for s in declared.split(";") if s]
declared = [tuple(float(v) for v in s.split(",")[:2]) for s in declared.split(";") if s]
used = set()
risers, notes = [], []
height_of = {}  # riser name -> its own height, when not the bar's h
picked_on_pan = False
for name, p in spots:
    if on(xy(pan), PAN_HALF, PAN_HALF, p):
        notes.append("%s on the pan" % name)
        picked_on_pan = picked_on_pan or name == picked_name
        continue
    if on(bar, bar_x / 2, bar_y / 2, p):
        notes.append("%s on the bar" % name); continue
    if touches(bar, bar_x / 2, bar_y / 2, p):
        sys.exit("%s at (%.3f, %.3f) straddles the bar's edge" % (name, p[0], p[1]))
    home = [i for i, d in enumerate(declared) if on(d, side / 2, side / 2, p)]
    if home:
        used.add(home[0]); risers.append((name, declared[home[0]]))
        if declared_h[home[0]] is not None:
            height_of[name] = declared_h[home[0]]
        notes.append("%s on the support at (%.3f, %.3f)%s" % (
            name, *declared[home[0]],
            ", %.0f mm tall" % (1e3 * declared_h[home[0]]) if declared_h[home[0]] is not None else ""))
        continue
    for d in declared:
        if touches(d, side / 2, side / 2, p):
            sys.exit("%s at (%.3f, %.3f) straddles the edge of the support at (%.3f, %.3f)"
                     % (name, p[0], p[1], d[0], d[1]))
    risers.append((name, p))
risers += [("empty%d" % (i + 1), d) for i, d in enumerate(declared) if i not in used]
height_of.update({"empty%d" % (i + 1): declared_h[i] for i in range(len(declared))
                  if i not in used and declared_h[i] is not None})
for i, (a, p) in enumerate(risers):
    for b, q in risers[i + 1:]:
        if abs(p[0] - q[0]) < side and abs(p[1] - q[1]) < side:
            sys.exit("the risers under %s and %s would overlap (%.0f mm squares)" % (a, b, side * 1e3))
    if abs(p[0] - bar[0]) < (side + bar_x) / 2 and abs(p[1] - bar[1]) < (side + bar_y) / 2:
        sys.exit("the riser under %s would overlap the bar" % a)
# The vessel the step picks up (the move's, or the pour's D) stands on "riser":
# the bar, or its own riser when it is not on the bar.
picked = dict(risers).get(picked_name)
out = []
if picked_on_pan and pan_support > 0.0:
    # SDL_PAN_SUPPORT_M (2026-12-08): the picked vessel stands on a support (side x side,
    # pan_support tall) set on the pan, so a level side grasp keeps the gripper above
    # the balance body (diag: the body alone blocked every grasp of B on the bare pan).
    # "riser" is that support, at the vessel, its top pan_support over the pan top.
    p = dict(spots)[picked_name][:2]
    c = xy(pan)
    if abs(p[0] - c[0]) > PAN_HALF - side / 2 + 1e-9 or abs(p[1] - c[1]) > PAN_HALF - side / 2 + 1e-9:
        sys.exit("a %.0f mm support under %s at (%.3f, %.3f) would not stand wholly on the %.0f mm pan at "
                 "(%.3f, %.3f)" % (side * 1e3, picked_name, p[0], p[1], 2e3 * PAN_HALF, c[0], c[1]))
    notes.append("%s on a %.0f mm support on the pan" % (picked_name, pan_support * 1e3))
    out.append("SDL_RISER_XY=%.4f,%.4f" % p)
    out.append("SDL_BEAKER_RISER_XY_M=%.3f" % side)
    out.append("SDL_BEAKER_RISER_Y_M=%.3f" % side)
    out.append("SDL_BEAKER_RISER_M=%.3f" % (float(top) + pan_support))
    boxes = ["riser_bar:%.4f,%.4f,%.3f,%.3f,%.3f" % (bar[0], bar[1], bar_x, bar_y, h)]
elif picked_on_pan:
    # The vessel the step picks stands on the pan (B -> C's B). The planner stands
    # its "beaker" on "riser", so that riser is a box the pan's size and the
    # balance's height (record_transfer_real.sh's SDL_SCALE_TOP_M, 0.092 with the
    # 2 mm tag pad), at the pan: the beaker stands at the pan top and is put back
    # there. It sits inside the balance body, which stays an obstacle.
    out.append("SDL_RISER_XY=%.4f,%.4f" % xy(pan))
    out.append("SDL_BEAKER_RISER_XY_M=%.3f" % (2 * PAN_HALF))
    out.append("SDL_BEAKER_RISER_Y_M=%.3f" % (2 * PAN_HALF))
    out.append("SDL_BEAKER_RISER_M=%.3f" % float(top))
    boxes = ["riser_bar:%.4f,%.4f,%.3f,%.3f,%.3f" % (bar[0], bar[1], bar_x, bar_y, h)]
elif picked is not None:
    out.append("SDL_RISER_XY=%.4f,%.4f" % picked)
    out.append("SDL_BEAKER_RISER_XY_M=%.3f" % side)
    out.append("SDL_BEAKER_RISER_Y_M=%.3f" % side)
    if picked_name in height_of:
        # the picked vessel's own support is not the bar's height (--support X,Y,H)
        out.append("SDL_BEAKER_RISER_M=%.3f" % height_of[picked_name])
    boxes = ["riser_bar:%.4f,%.4f,%.3f,%.3f,%.3f" % (bar[0], bar[1], bar_x, bar_y, h)]
else:
    boxes = []
boxes += ["riser_%s:%.4f,%.4f,%.3f,%.3f,%.3f" % (n, p[0], p[1], side, side, height_of.get(n, h))
          for n, p in risers if n != picked_name]
if boxes:
    out.append("SDL_RISERS=" + ";".join(boxes))
print("\n".join(out))
print("# risers: %s; %s" % (", ".join("%s (%.3f, %.3f)" % (n, p[0], p[1]) for n, p in risers) or "none",
                            "; ".join(notes) or "-"), file=sys.stderr)
PY
)" || die "the risers do not fit (see above)"
    while read -r kv; do [[ -n "$kv" ]] && envs+=("$kv"); done <<< "$riser_env"
  fi
  [[ -n "$PLACE" ]] && envs+=("SDL_PLACE_XY=$PLACE")
  [[ -n "$MOVE" ]] && envs+=("SDL_TOP_GRASP=${SDL_TOP_GRASP:-beaker}" "SDL_SPOUT_CLEAR_DEG=${SDL_SPOUT_CLEAR_DEG:-15}")
  # ...and is set down with its tag plate where the scorer will look for it on the pan, 15 deg
  # inside the scorer's band so the optimizer's yaw drift stays in (cutamp SDL_PLACE_PLATE_DEG).
  [[ -n "$MOVE" && -n "${SDL_SCORE_PLATE_ON_PAN:-}" ]] && envs+=("SDL_PLACE_PLATE_DEG=$SDL_SCORE_PLATE_ON_PAN" \
    "SDL_PLACE_PLATE_TOL_DEG=${SDL_PLACE_PLATE_TOL_DEG:-$(( ${SDL_SCORE_PLATE_TOL:-30} > 15 ? ${SDL_SCORE_PLATE_TOL:-30} - 15 : ${SDL_SCORE_PLATE_TOL:-30} ))}")
  [[ -n "$MATERIAL" || $GRASP_ONLY == 1 ]] && envs+=("SDL_SCORE_MIN_TILT=0")
  [[ -n "$MATERIAL" ]] && envs+=("SDL_SCORE_CONTROLLER_POUR=1")
  # ...and is planned to START where the controller pours from (author 2026-12-08, "Yes,
  # move it"): the source's axis 0.055 m back from the target's along the way the planned
  # grasp points the fingertips, which the controller tips the vessel toward, so its lip
  # sits lip_gap outside the near rim (pouring_controller.yaml geometry: receiver_radius
  # 0.025 + lip_gap 0.005 + vessel_radius 0.025; envs/transfer.py, cutamp samplers
  # SDL_POUR_AXIS_OFFSET_M). SDL_POUR_AXIS_OFFSET_M=0 turns it off.
  [[ -n "$MATERIAL" ]] && envs+=("SDL_POUR_AXIS_OFFSET_M=${SDL_POUR_AXIS_OFFSET_M-0.055}")
  # ...with the source's spout on the pour side: the fingertips (the way the controller tips
  # it) within SDL_POUR_SPOUT_TOL_DEG of the spout, plate bearing + 90 (cutamp samplers;
  # author 2026-12-09 after B -> C poured 55 deg off B's spout; 30, not 20: "어느정도만 맞으면
  # 돼"). 0 turns it off.
  [[ -n "$MATERIAL" ]] && envs+=("SDL_POUR_SPOUT_TOL_DEG=${SDL_POUR_SPOUT_TOL_DEG-30}")
  # Every real-cell plan ends with a planned way home (cutamp motion_solver): a plan without
  # one ended beside B and the executor's MoveIt home knocked it (2026-12-09).
  envs+=("SDL_REQUIRE_GO_HOME=${SDL_REQUIRE_GO_HOME-1}")
  # ...and pours the controller can tip far enough from their handover: side grasps sampled with
  # the hand either way round about its axis (the jaws close the same; j6 sits pi apart), and only
  # handovers that reach 100 deg for a pour-all, 69 (liquid max_tilt) to weight (cutamp
  # particle_initialization SDL_POUR_MIN_REACH_DEG). 2026-12-09: 9 of 11 B -> C plans stopped at
  # 45-84 deg on j6's limit; all 11 reached 100 with the hand turned over.
  if [[ -n "$MATERIAL" ]]; then
    # The hand turned over (SDL_SIDE_GRASP_FLIP=1/both) tips further, but it picks B off the pan
    # only in an arm pose no upright carry leaves (12-09 16:40), so not by default.
    envs+=("SDL_SIDE_GRASP_FLIP=${SDL_SIDE_GRASP_FLIP-}")
    # Pour-all tips to 92 deg and holds (the author, 12-09: "92도 이렇게만 잡아도 돼").
    [[ "$GRAMS" == all ]] && reach=92 || reach=69
    envs+=("SDL_POUR_MIN_REACH_DEG=${SDL_POUR_MIN_REACH_DEG-$reach}")
  fi
  for k in SDL_TABLE_Z_M SDL_BEAKER_RISER_M SDL_BEAKER_RISER_XY_M SDL_BEAKER_RISER_Y_M SDL_RISER_XY \
           SDL_RISERS SDL_SCALE_TOP_M SDL_SCALE_BODY_BEARING_DEG SDL_GRIPPER_FLANGE_M SDL_GRIPPER_FLANGE_RADIUS_M \
           SDL_RACK_BOXES SDL_WRIST_CAMERA_MOUNT_DEG SDL_GRIPPER_YAW_DEG SDL_GRASP_BETA_MIN_DEG \
           SDL_GRASP_BETA_MAX_DEG SDL_GRASP_H_FRAC SDL_GRASP_STANDOFF_M PLAN_TIMEOUT PLAN_BUDGET_S CUDA_VISIBLE_DEVICES \
           SDL_TOP_GRASP SDL_TOP_GRASP_DEPTH_M SDL_SPOUT_CLEAR_DEG SDL_SPOUT_FROM_PLATE_DEG \
           SDL_PLACE_PLATE_DEG SDL_PLACE_PLATE_TOL_DEG \
           SDL_SCORE_PLATE_TOL SDL_SCORE_PLATE_ON_PAN SDL_DIAG_PICK SDL_DIAG_PICK_SHIFTS SDL_GRIPPER_STACK_BOX_M SDL_GRIPPER_BODY_BOX_M \
           SDL_POUR_AXIS_OFFSET_M SDL_POUR_HEADING_DEG SDL_POUR_HEADING_TOL_DEG SDL_APPROACH_RETRY_TIMEOUT_S; do
    # set above (the risers of --risers/--move) wins over the caller's value
    set_here=0; for e in "${envs[@]}"; do [[ $e == "$k="* ]] && set_here=1; done
    [[ $set_here == 1 ]] && continue
    [[ -n "${!k:-}" ]] && envs+=("$k=${!k}")
  done
  # Two planners on two hosts (the 2026-12-10 series races rcilab-3007 and rci-pc on split seeds)
  # may start a run in the same second; the id names the local run folder, so claim it by an
  # atomic mkdir and take the next second if the other one has it.
  while :; do STAMP="$(date +%Y%m%d-%H%M%S)"; mkdir -p "$LOCAL_RUNS" && mkdir "$LOCAL_RUNS/$STAMP" 2> /dev/null && break; sleep 1; done
  echo "=== planning on $HOST, run $STAMP, seeds ${SEEDS[*]}: ${envs[*]:-(record_transfer_real.sh defaults)}"
  status "planning on $HOST (Isaac Sim + cuTAMP), run $STAMP, seeds ${SEEDS[*]}"
  # The quoted heredoc is the remote script; its arguments are quoted with %q
  # because ssh joins its command line into one string for the remote shell.
  "${SSH[@]}" "$HOST" "bash -s -- $(q "$(rpath "$ROOT_R")" "$(rpath "$RUNS/$STAMP")" "${envs[@]}" -- "${SEEDS[@]}")" <<'REMOTE' \
    || die "could not start the remote run"
set -eo pipefail
# The host's own environment (see ~/.sdl_plan_env above); conda's activate hooks may
# return non-zero or read unset variables, so not under -e/-u.
if [[ -f ~/.sdl_plan_env ]]; then set +eu; source ~/.sdl_plan_env; set -e; fi
root=$(eval echo "$1"); run=$(eval echo "$2"); shift 2
envs=(); while [[ "$1" != -- ]]; do envs+=("$1"); shift; done; shift
[[ -e "$run/PID" ]] && { echo "run directory already used: $run" >&2; exit 3; }
mkdir -p "$run" && cd "$root"
env "${envs[@]}" setsid nohup bash -c '
  run=$1; shift
  scripts/real_cell/record_transfer_real.sh "$run" "$@" &&
    python3 scripts/real_cell/score_real_trajectories.py "$run" --export ${SDL_SCORE_POSTURE:+--posture-$SDL_SCORE_POSTURE} \
      ${SDL_SCORE_MIN_TILT:+--min-tilt $SDL_SCORE_MIN_TILT} ${SDL_SCORE_PLATE_TOL:+--plate-tol $SDL_SCORE_PLATE_TOL} ${SDL_SCORE_PLATE_ON_PAN:+--plate-on-pan=$SDL_SCORE_PLATE_ON_PAN} \
      ${SDL_SCORE_CONTROLLER_POUR:+--controller-pour}
  echo $? > "$run/EXIT"' _ "$run" "$@" > "$run/remote.log" 2>&1 < /dev/null &
echo $! > "$run/PID"
REMOTE
fi
[[ -n "$STAMP" ]] || die "no run id"
RUN_R="$(rpath "$RUNS/$STAMP")"
LOCAL="$(eval echo "$(rpath "$RUNS/$STAMP")")"
mkdir -p "$LOCAL"
# What THIS side asked for, so the check below can tell a request that never
# reached the planner from one that did (SCENE_ENV.txt alone shows only the latter).
[[ $MODE == new ]] && printf '%s\n' "${envs[@]}" "HOST=$HOST" "RECEIVER_RIM=$RECEIVER" "GRASP_MARKER=$GRASP_MARKER" \
  "POUR_FROM=${FROM:-beaker1}" "POUR_TO=${TO:-beaker2}" "OBSTACLE=$OTHER" \
  ${MOVE:+"MOVE=$MOVE"} ${PLACE:+"PLACE=$PLACE"} ${WRIST[*]:+"WRIST=${WRIST[*]}"} \
  ${WRIST_LINES:+"WRIST_LINES=$WRIST_LINES"} \
  ${ASSUMED_LINES:+"ASSUMED=1"} $([[ $NO_THIRD == 1 ]] && echo NO_THIRD=1) > "$LOCAL/REQUEST.env"

# --- follow it to the end ------------------------------------------------------
if [[ $MODE != fetch ]]; then
  hint="$0 --attach $STAMP"; [[ $REPLAY == 1 ]] && hint+=" --replay"
  trap 'echo; echo "detached; the remote run continues. Re-join with: $hint" >&2; exit 130' INT
  echo "=== following $HOST:$RUNS/$STAMP/remote.log (Ctrl-C only detaches; the run goes on)"
  status "planning on $HOST, run $STAMP: following its log"
  "${SSH[@]}" "$HOST" "run=$RUN_R; [ -e \$run/PID ] || { echo 'no such run' >&2; exit 3; }
    tail -n +1 -F \$run/remote.log 2>/dev/null & t=\$!
    while [ ! -e \$run/EXIT ] && kill -0 \$(cat \$run/PID) 2>/dev/null; do sleep 2; done
    sleep 1; kill \$t"
  rc=$?
  trap - INT
  [[ $rc -eq 3 ]] && die "no run $STAMP on $HOST"
  [[ $rc -eq 0 ]] || die "lost the connection; the remote run continues. Re-join with: $hint"
fi
code="$("${SSH[@]}" "$HOST" "cat $RUN_R/EXIT 2>/dev/null")"
[[ -n "$code" ]] || die "the remote run ended without writing EXIT (killed?); see $HOST:$RUNS/$STAMP/remote.log"
[[ "$code" == 0 ]] || die "the remote run failed (exit $code); see $HOST:$RUNS/$STAMP/remote.log"

# --- bring the trajectories home and check them --------------------------------
for f in remote.log SCENE_ENV.txt COMMIT transfer_real.csv deliver; do
  scp -q -r -o BatchMode=yes "$HOST:$RUNS/$STAMP/$f" "$LOCAL/" 2>/dev/null || true
done
compgen -G "$LOCAL/deliver/*.csv" >/dev/null || die "no trajectory was accepted; the score table is in $LOCAL/remote.log:
$(grep -A40 '^seed ' "$LOCAL/remote.log" 2>/dev/null | head -40)"

status "fetched run $STAMP; checking the trajectories against the request"
BEST="$(python3 - "$LOCAL" "$MATCH_TOL_M" "$USE_SEED" <<'PY'
"""Check each meta against the positions the run was asked to plan for, and write
the cell layout the replay gate compares it with."""
import glob, json, math, os, re, sys
run, tol = sys.argv[1], float(sys.argv[2])
def read_env(name):
    path = os.path.join(run, name)
    if not os.path.exists(path):
        return {}
    return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)
env, asked = read_env("SCENE_ENV.txt"), read_env("REQUEST.env")
for k in ("SDL_LAYOUT_XY", "SDL_SCALE_PAN_XY", "SDL_TARGET_VESSEL", "SDL_TAG_PLATES"):
    if k in asked and env.get(k) != asked[k]:
        sys.exit("the remote ran with %s=%r, but %r was asked for" % (k, env.get(k), asked[k]))
# The pour target stands at the pan centre: the flask, or beaker2 in the
# two-beaker cell.
target = env.get("SDL_TARGET_VESSEL", "flask") or "flask"
want = {}
for item in env.get("SDL_LAYOUT_XY", "").split(";"):
    name, _, xy = item.strip().partition(":")
    if name in ("beaker", "beaker2", "beaker3") and xy:
        want[name] = [float(v) for v in xy.split(",")[:2]]
if target not in want and env.get("SDL_SCALE_PAN_XY"):
    want[target] = [float(v) for v in env["SDL_SCALE_PAN_XY"].split(",")]
ok = []
for meta_path in sorted(glob.glob(os.path.join(run, "deliver", "*.meta.json"))):
    base = meta_path[:-len(".meta.json")]
    lay = json.load(open(meta_path)).get("layout_the_trajectory_assumes") or {}
    bad = []
    for name, xy in want.items():
        got = lay.get(name, {}).get("xy")
        if got is None or math.hypot(got[0] - xy[0], got[1] - xy[1]) > tol:
            bad.append("%s planned at %s, asked for %s" % (name, got, xy))
    if bad:
        print("REFUSED %s: %s" % (os.path.basename(base), "; ".join(bad)), file=sys.stderr)
        continue
    lines = ["# The cell layout %s.csv assumes, from its meta (run %s)."
             % (os.path.basename(base), os.path.basename(run))]
    if asked.get("MOVE"):
        lines += ["# A move (place_real): beaker is %s, picked off its riser and set down at"
                  % asked["MOVE"],
                  "# (%s); beaker2 and beaker3 stay where they stand. The positions sent to the"
                  % asked.get("PLACE", "?"),
                  "# planner are used; the rest are copied from the meta. The replay senses",
                  "# nothing: every beaker and riser must stand exactly here."]
    else:
        lines += ["# beaker and %s are the positions sent to the planner; the rest are copied" % target,
                  "# from the meta. The replay senses nothing: the beaker must stand ON its",
                  "# riser, and the %s at the centre of the balance pan, exactly here." % target]
    lines.append("layout:")
    for name in sorted(lay):
        x, y = lay[name]["xy"]
        if name in want:
            x, y = want[name]
        lines.append("  %s:\n    xy: [%.4f, %.4f]" % (name, x, y))
        if name not in ("beaker", "flask", "beaker2", "beaker3") and lay[name].get("yaw_deg") is not None:
            lines.append("    yaw_deg: %.1f" % lay[name]["yaw_deg"])
    # The pour the plan was made for, where sdl_cell_tasks' sdl_beaker_transfer
    # reads it: beaker2's rim and beaker1's bottom centre as perception gave them
    # to the planner, and beaker1 set back where it was taken from.
    rim, marker = asked.get("RECEIVER_RIM", ""), asked.get("GRASP_MARKER", "")
    if target == "beaker2" and rim and marker:
        lines += ["# The pour this plan was made for (REQUEST.env): beaker2's rim centre and",
                  "# beaker1's bottom centre as perception measured them, base_link, m.",
                  "pour:",
                  "  receiver_rim: [%s]" % ", ".join(v.strip() for v in rim.split(",")),
                  "  grasp_marker: [%s]" % ", ".join(v.strip() for v in marker.split(",")),
                  "  put_back: start"]
    open(base + "_cell.yaml", "w").write("\n".join(lines) + "\n")
    ok.append(re.search(r"seed(\d+)$", base).group(1))
# score_real_trajectories.py prints the accepted seeds best (smallest lip error, or with
# --material the shortest align) first
m = re.search(r"best first: (.*)", open(os.path.join(run, "remote.log"), errors="ignore").read())
order = re.findall(r"seed (\d+)", m.group(1)) if m else []
best = next((s for s in order if s in ok), ok[0] if ok else "")
use = sys.argv[3] if len(sys.argv) > 3 else ""
if use:
    if use not in ok:
        sys.exit("--use-seed %s: not an accepted seed (accepted: %s)" % (use, ", ".join(ok) or "none"))
    if use != best:
        print("replaying seed %s as asked (--use-seed), not the best-scored seed %s" % (use, best),
              file=sys.stderr)
    best = use
print(best)
PY
)" || die "checking the trajectories failed"
[[ -n "$BEST" ]] || die "every trajectory was refused (see above); nothing to replay"

CSV="$LOCAL/deliver/traj_realcell_seed${BEST}.csv"
META="${CSV%.csv}.meta.json"; CELL="${CSV%.csv}_cell.yaml"
echo
echo "=== ready: $CSV"
if grep -q '^ASSUMED=1$' "$LOCAL/REQUEST.env" 2>/dev/null; then
  echo "!!! planned on ASSUMED positions (--assume), not perceived ones: a test of the pipeline, not a plan for the arm"
  [[ $REPLAY == 0 ]] || die "--replay of a run planned on assumed positions; nothing moved"
fi
echo "the physical objects must stand here (base_link, m):"
awk '/^  [a-z]/ { keep = /^  (beaker|beaker2|beaker3|riser|riser_[a-z0-9_]+|flask|scale|tag_beaker|tag_beaker2|tag_beaker3|rack_[a-z0-9_]+):/ } keep' "$CELL"
pf="$(sed -n 's/^POUR_FROM=//p' "$LOCAL/REQUEST.env" 2>/dev/null)"
pt="$(sed -n 's/^POUR_TO=//p' "$LOCAL/REQUEST.env" 2>/dev/null)"
po="$(sed -n 's/^OBSTACLE=//p' "$LOCAL/REQUEST.env" 2>/dev/null)"
pm="$(sed -n 's/^MOVE=//p' "$LOCAL/REQUEST.env" 2>/dev/null)"
if [[ -n "$pm" ]]; then
  echo "(planner names: beaker = $pf, moved to ($(sed -n 's/^PLACE=//p' "$LOCAL/REQUEST.env")); beaker2 = $pt, beaker3 = $po)"
elif [[ -n "$po" ]] || grep -q '^NO_THIRD=1$' "$LOCAL/REQUEST.env" 2>/dev/null; then
  echo "(planner names: beaker = $pf, beaker2 = $pt${po:+, beaker3 = $po})"
  echo "the pour reads the held vessel from held_beaker: relay $pf there before the replay:"
  echo "  ros2 run sdl_cell_tasks held_vessel_relay --ros-args -p source:=$pf"
fi
# The two-beaker cell's own task when it pours: sdl_beaker_transfer reads the
# trajectory, the cell and the pour target from the plan's files. Each task's
# own parameters go in a task_params file beside the plan, which check_replay.py
# writes from the very tree it builds below.
TRANSFER=""
[[ -n "$MATERIAL" && $TARGET == beaker2 ]] && grep -q '^pour:' "$CELL" && TRANSFER=1
PARAMS="${CSV%.csv}.task_params.yaml"
pour_what() {   # what the pour step pours, for the messages
  if [[ $GRAMS == all ]]; then echo "all of the $MATERIAL (no scale)"; else echo "$GRAMS g of $MATERIAL by weight"; fi
}
check=(python3 "$ROOT/scripts/real_cell/check_replay.py" "${CSV%.csv}" --home-via "$HOME_VIA"
       --repeat "$REPEAT" --write-params "$PARAMS")
if [[ $GRASP_ONLY == 1 ]]; then
  [[ -z "$MATERIAL" && $REPEAT == 1 ]] || die "--grasp-only grasps and lets go; it pours nothing (no --material, --repeat)"
  LAUNCH=(ros2 launch cho_task_manager run_task_manager.launch.py task:=sdl_grasp_trial robot_type:=fr5)
  check+=(--grasp-only)
  echo "grasp only: reach, close on beaker1, check, open, back off, home"
elif [[ -n "$TRANSFER" ]]; then
  LAUNCH=(ros2 launch cho_task_manager run_task_manager.launch.py task:=sdl_beaker_transfer robot_type:=fr5)
  check+=(--transfer --grams "$GRAMS" --material "$MATERIAL" --flow-index "${FLOW:-0}")
  [[ -n "$POUR_TIMEOUT" ]] && check+=(--pour-timeout "$POUR_TIMEOUT")
  echo "pour: $(pour_what), handed to the pouring controller, into the rim at ($RECEIVER)"
else
LAUNCH=(ros2 launch cho_task_manager run_task_manager.launch.py task:=sdl_trajectory_replay robot_type:=fr5
        "replay_trajectory:=$CSV" "replay_meta:=$META" "replay_layout:=$CELL")
if [[ -n "$MATERIAL" ]]; then
  # The two-beaker transfer sets beaker1 back where it took it from, so the pose
  # node holds the pose it had (the wrist's, if a recovery measured it) again
  # rather than believing whatever a standing camera makes of its tag next.
  PUT_BACK=elsewhere; [[ $TARGET == beaker2 ]] && PUT_BACK=start
  check+=(--grams "$GRAMS" --material "$MATERIAL" --flow-index "${FLOW:-0}"
          --receiver "$RECEIVER" --grasp-marker "$GRASP_MARKER" --put-back "$PUT_BACK")
  [[ -n "$POUR_TIMEOUT" ]] && check+=(--pour-timeout "$POUR_TIMEOUT")
  echo "pour: $(pour_what), handed to the pouring controller, into the rim at ($RECEIVER)"
elif [[ -n "$MOVE" ]]; then
  echo "move: replayed as recorded -- pick $MOVE, carry, set it down at ($PLACE)"
else
  echo "pour: replayed as recorded (no --material), nothing is weighed"
fi
fi
LAUNCH+=("task_params:=$PARAMS" "home_via:=$HOME_VIA" ${REPLAY_ARGS:-})
if [[ $REPEAT != 1 ]]; then
  [[ -n "$MATERIAL" ]] || die "--repeat $REPEAT repeats a pour, and there is none without --material"
  echo "pour: $REPEAT trials, each after the first on scripts/real_cell/next_trial.sh"
fi
# Build the replay tree here, without ticking it: whatever the task refuses at
# build time (layout gate, pour splice, velocity limits) is refused before
# anyone is asked to stand back from the arm.
(set +u; source /opt/ros/humble/setup.bash && source "$CELL_WS/install/setup.bash" && cd /tmp && "${check[@]}") \
  || die "the replay tree does not build for this trajectory (see above); nothing moved"
echo "plan: ${CSV%.csv} (task_params $PARAMS)"
echo
echo "with the real bringup running (home_via:=moveit needs bringup_real_moveit; on"
echo "bringup_real_robot use --home-via direct), the scale relay and the pose node:"
echo "  $(q "${LAUNCH[@]}")"
# The trajectory monitor.sh shows from here on.
printf '%s\n' "${CSV%.csv}" > "$LOCAL_RUNS/CURRENT.tmp" && mv -f "$LOCAL_RUNS/CURRENT.tmp" "$LOCAL_RUNS/CURRENT"
status "ready: run $STAMP seed $BEST checked; waiting for the replay to be confirmed"
[[ $REPLAY == 1 ]] || { status "ready: run $STAMP seed $BEST (not replayed)"; exit 0; }

if [[ $YES != 1 ]]; then
  [[ -t 0 ]] || die "--replay moves the arm; confirm interactively or pass --yes"
  read -r -p "The arm will move. Vessels exactly as above, bringup up, area clear? [yes/N] " ans
  [[ "$ans" == yes ]] || die "not confirmed; nothing moved"
fi
# NOT set -u around these: the ROS setup scripts read unbound variables.
set +u
source /opt/ros/humble/setup.bash
source "$CELL_WS/install/setup.bash"
status "REPLAYING run $STAMP seed $BEST on the FR5${MATERIAL:+, pouring $(pour_what) into the rim at ($RECEIVER)}"
"${LAUNCH[@]}"
rc=$?
status "replay of run $STAMP seed $BEST ended (exit $rc)"
exit $rc
