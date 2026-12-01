#!/usr/bin/env bash
# One-time root setup of the laptop (the FR5 control PC) for the PN64 perception PC
# (ros2_cell_ws/PERCEPTION_NUC.md):
#
#   sudo bash scripts/real_cell/laptop_setup.sh
#
# Puts the hostname back to "home" (pn64 was meant for the PN64), and serves time
# to the PN64 over the wired link, so the PN64's image stamps and this laptop's
# arm TF share one clock. chrony replaces systemd-timesyncd and keeps taking
# this laptop's own time from the internet pools as before.
set -euo pipefail

echo "== hostname home"
hostnamectl set-hostname home

echo "== chrony, serving time to 10.10.0.0/24"
apt-get install -y chrony
mkdir -p /etc/chrony/conf.d
printf 'allow 10.10.0.0/24\nlocal stratum 10\n' > /etc/chrony/conf.d/pn64.conf
systemctl restart chrony
sleep 2
chronyc tracking | head -5

echo "done."
