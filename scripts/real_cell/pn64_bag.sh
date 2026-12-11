#!/usr/bin/env bash
# Record a real-cell run's cameras and state on PN64 itself, as on 2026-12-06/07: the images
# stay on PN64 (only positions cross the network), the laptop just starts and stops it.
#
#   scripts/real_cell/pn64_bag.sh start LABEL [MAX_SECONDS]   # bag ~/bags/<YYYYMMDD>_<LABEL> on PN64
#   scripts/real_cell/pn64_bag.sh stop                        # SIGINT every bag this script started
#   scripts/real_cell/pn64_bag.sh status
#   VIDEO=1 scripts/real_cell/pn64_bag.sh start LABEL         # the same, plus the three colour streams
#   DRY=1 scripts/real_cell/pn64_bag.sh start LABEL           # print the remote command only
#
# MAX_SECONDS (default 1800) is a safety stop (timeout -s INT) for a bag nobody stopped.
# DATA ONLY BY DEFAULT (author, 2026-12-09 23:1x: "영상 같은 경우에는 하나의 데모만 저장하고,
# 나머지는 하지 말자"): TF, joints, the scale, the four beaker poses, the pose node's per-camera
# verdicts (/perception/object_visibility: fused, one camera, or recovered by the wrist) and the
# pour controller's state and transitions -- about 50 MB a run. film_sync.py (hand-held film
# against /joint_states) works from that. VIDEO=1 adds the side_1, side_2 and wrist colour
# streams (12-07's chain set, for render_run_video.py) for the ONE demo run that keeps video;
# in run_03's bag the wrist stream alone was 1.15 GB of 1.2 GB. PN64 = home@10.10.0.2 unless
# PN64 is set.
set -euo pipefail
PN64=${PN64:-home@10.10.0.2}
TOPICS="/tf /tf_static /joint_states /scale/reading
/perception/object_pose/beaker1 /perception/object_pose/beaker2 /perception/object_pose/beaker3
/perception/object_pose/held_beaker /perception/object_visibility
/pouring_controller/controller_state /pouring_controller/transition_event
/controller_action_server/pouring_controller/_action/feedback
/controller_action_server/pouring_controller/_action/status"
VIDEO_TOPICS="/side_1/rgb/image_raw/compressed /side_2/side_2/color/image_raw/compressed
/wrist/wrist/color/image_raw/compressed"
[[ "${VIDEO:-0}" == 1 ]] && TOPICS="$VIDEO_TOPICS $TOPICS"
TOPICS=$(tr '\n' ' ' <<< "$TOPICS")
SET=$([[ "${VIDEO:-0}" == 1 ]] && echo "data + video" || echo "data only")

remote() {
  if [[ -n "${DRY:-}" ]]; then echo "ssh $PN64 '$1'"; return 0; fi
  ssh -n -o ConnectTimeout=5 "$PN64" "$1"
}

case "${1:-}" in
  start)
    label=${2:?pn64_bag.sh start LABEL [MAX_SECONDS]}
    [[ $label =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "pn64_bag: LABEL takes letters, digits, _ . - only" >&2; exit 2; }
    max=${3:-1800}
    name="$(date +%Y%m%d)_$label"
    remote "mkdir -p ~/bags; test ! -e ~/bags/$name || { echo \"pn64_bag: ~/bags/$name exists\"; exit 3; };
source /opt/ros/humble/setup.bash; source ~/perception_ws/install/setup.bash;
export FASTRTPS_DEFAULT_PROFILES_FILE=\$(ros2 pkg prefix --share sdl_cell_bringup)/config/real/fastdds_large_images.xml;
setsid nohup timeout -s INT $max ros2 bag record --include-hidden-topics -o ~/bags/$name $TOPICS > /tmp/pn64_bag_$name.log 2>&1 < /dev/null & disown;
echo \"pn64_bag: recording ~/bags/$name, $SET (stops by itself after $max s)\""
    [[ -n "${DRY:-}" ]] && exit 0
    # a recorder that died at once (no perception up, a typo) shows here rather than after the run
    for _ in 1 2 3 4 5 6 7 8; do
      remote "grep -q 'Subscribed to topic' /tmp/pn64_bag_$name.log 2>/dev/null" && break || true
      sleep 1
    done
    remote "pgrep -f 'bag record --include-hidden-topics -o /home/[^ ]*/bags/$name' > /dev/null && echo \"pn64_bag: \$(grep -c 'Subscribed to topic' /tmp/pn64_bag_$name.log) topics subscribed\" || { echo 'pn64_bag: the recorder is NOT running:'; tail -5 /tmp/pn64_bag_$name.log; exit 4; }"
    ;;
  stop)
    # only the timeout wrapper gets the SIGINT; it hands it on once, and rosbag2 closes the bag
    remote "pkill -INT -f '^timeout -s INT [0-9]+ ros2 bag record --include-hidden-topics -o /home/[^ ]*/bags/' && echo 'pn64_bag: stopping' || echo 'pn64_bag: nothing recording'"
    [[ -n "${DRY:-}" ]] && exit 0
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      remote "pgrep -f 'ros2 bag record --include-hidden-topics -o /home/[^ ]*/bags/' > /dev/null" || break
      sleep 1
    done
    remote "ls -dt ~/bags/*/ | head -3 | xargs -r du -sh"
    ;;
  status)
    remote "pgrep -af 'ros2 bag record' | cut -c1-160 || echo 'pn64_bag: nothing recording'; ls -dt ~/bags/*/ | head -5 | xargs -r du -sh"
    ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
