"""Read the object layout a trial was run against, out of its Isaac Sim log.

Shared by the recorder (which stores the layout alongside the waypoints) and the
exporter (which recovers it when the recorder was run without the log). Kept in
its own module so the exporter, which is plain post-processing, does not have to
import rclpy just to reuse a regex.
"""
import re

LAYOUT = re.compile(r"\[Task\]\s+(beaker2|beaker3|beaker|flask|magnet|box|stirrer)\s+"
                    r"xy=\(([-\d.]+),([-\d.]+)\)\s+yaw=([-\d.]+)deg")
HOME = re.compile(r"\[Task\]\s+home_arm\(rad\) = \[([-\d.,\s]+)\]")
# Furniture the scene stands vessels on -- the balance under the pour target,
# the riser under the source vessel. Not movables, but a replay has to set them
# up or the vessels are at the wrong height, so they are recovered too. One
# pattern for both: they are printed identically and naming them separately is
# how the riser came to be missing from a delivered file.
FURNITURE = re.compile(r"\[Task\]\s+(scale|riser_\w+|riser|tag_beaker2|tag_beaker3|tag_beaker|rack_\w+)\s+xy=\(([-\d.]+),\s*([-\d.]+)\)\s+"
                       r"yaw=([-\d.]+)deg\s+dims=\[([-\d.,\s]+)\]")


def read_layout(path):
    """(objects, home_arm_rad) from a sim log; empty dict / None if absent."""
    objs, home = {}, None
    try:
        for ln in open(path, errors="ignore"):
            m = LAYOUT.search(ln)
            if m:
                objs[m.group(1)] = {"xy": [float(m.group(2)), float(m.group(3))],
                                    "yaw_deg": float(m.group(4))}
            m = HOME.search(ln)
            if m:   # the last: SDL_HOME_ARM (task.py _apply_home_arm) follows the seed's line
                home = [float(v) for v in m.group(1).split(",")]
            m = FURNITURE.search(ln)
            if m:
                objs[m.group(1)] = {
                    "xy": [float(m.group(2)), float(m.group(3))],
                    "yaw_deg": float(m.group(4)),
                    "dims": [float(v) for v in m.group(5).split(",")]}
    except OSError:
        pass
    return objs, home
