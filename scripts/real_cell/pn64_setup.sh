#!/usr/bin/env bash
# One-time root setup of the PN64, the cell's perception PC (ros2_cell_ws/PERCEPTION_NUC.md).
# Run it from the laptop, which asks for the PN64's password once:
#
#   scp scripts/real_cell/pn64_setup.sh home@10.10.0.2:   # done for you already
#   ssh -t home@10.10.0.2 sudo bash pn64_setup.sh
#
# Installs the camera drivers and the tag detector the perception launch runs,
# lets the user open the OAK, names the machine pn64, and takes its time from
# the laptop (10.10.0.1), whose arm TF the wrist camera's poses are looked up in.
set -euo pipefail

echo "== camera drivers, tag detector, rectifier"
apt-get update
apt-get install -y \
  ros-humble-realsense2-camera ros-humble-realsense2-description \
  ros-humble-depthai-ros-driver ros-humble-depthai-descriptions \
  ros-humble-apriltag-ros ros-humble-apriltag-msgs ros-humble-image-proc \
  python3-numpy python3-yaml

echo "== OAK (Movidius) USB permission"
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' > /etc/udev/rules.d/80-movidius.rules
udevadm control --reload-rules
udevadm trigger

echo "== hostname pn64"
hostnamectl set-hostname pn64
if grep -q '^127\.0\.1\.1' /etc/hosts; then
  sed -i 's/^127\.0\.1\.1[[:space:]].*/127.0.1.1\tpn64/' /etc/hosts
else
  printf '127.0.1.1\tpn64\n' >> /etc/hosts
fi

echo "== time from the laptop (10.10.0.1)"
mkdir -p /etc/chrony/sources.d
# trust: never let the internet pools outvote the laptop -- the PN64 must share its clock,
# not merely agree with the internet within a few ms (the laptop was dropped as a falseticker
# on 2026-12-01 while it was still settling).
echo 'server 10.10.0.1 iburst prefer trust' > /etc/chrony/sources.d/laptop.sources
systemctl restart chrony

echo "done. Once the laptop serves time (laptop_setup.sh), 'chronyc sources' here lists 10.10.0.1 with ^*."
