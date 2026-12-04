"""Beaker AprilTag mount: a square tag plate joined to a round pad by a bridge.

Top view, extruded THICK mm (x along the bridge, y across it):

    +--------+
    |  tag   |                  ___
    |        |-----------------/   \\
    |   +    |---- bridge -----| + |
    |        |-----------------\\___/
    | plate  |
    +--------+
      SQUARE                   2 * R
        |<------ CENTER -------->|

The plate is the tag's printed plate: the 70 mm black square plus a white
border of one cell on each side, 8.75 mm printed (0.9 cm). That is 87.5 mm, and
SQUARE is 88 so the cut paper has a hair of margin. CENTER, plate centre to pad
centre, is 110 mm. The pad, bridge and thickness match the first version,
square_circle_connector_r20_gap30.stl (a 40 mm plate at CENTER 70):
`python3 make_tag_mount.py 40 70` reproduces that file's outline.

    python3 make_tag_mount.py [SQUARE_MM] [CENTER_MM] [OUT.stl]
"""
import math
import sys

SQUARE = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0 + 2 * 9.0
CENTER = float(sys.argv[2]) if len(sys.argv) > 2 else 110.0
R = 20.0          # round pad radius, unchanged
BRIDGE_W = 8.0    # unchanged
THICK = 2.0       # unchanged
SEGMENTS = 128    # around the full circle

h, b = SQUARE / 2.0, BRIDGE_W / 2.0
cx = CENTER                           # pad centre; the plate's is the origin
GAP = cx - R - h                      # plate edge to pad edge
if GAP <= 0:
    raise SystemExit(f'CENTER {CENTER:g} puts the pad inside the plate')
phi = math.asin(b / R)                # half-angle the bridge takes out of the pad
steps = max(2, round(SEGMENTS * (2 * math.pi - 2 * phi) / (2 * math.pi)))
arc = [(cx + R * math.cos(a), R * math.sin(a))
       for a in (math.pi + phi + i * (2 * math.pi - 2 * phi) / steps
                 for i in range(steps + 1))]      # y = -b, CCW round, y = +b

# The outline as three convex pieces that share their seams vertex for vertex,
# so each can be fanned and the solid still closes: plate, bridge, pad (the
# arc, closed by the chord where the bridge lands).
plate = [(-h, -h), (h, -h), (h, -b), (h, b), (h, h), (-h, h)]
bridge = [(h, -b), arc[0], arc[-1], (h, b)]
pad = arc

# The outer loop, CCW, for the side walls.
loop = [(-h, -h), (h, -h), (h, -b)] + arc + [(h, b), (h, h), (-h, h)]

facets = []


def tri(p, q, r):
    facets.append((p, q, r))


def cap(poly, fan_from):
    for i in range(len(poly) - 1):
        p, q = poly[i], poly[i + 1]
        tri((*fan_from, THICK), (*p, THICK), (*q, THICK))   # top, +z
        tri((*fan_from, 0.0), (*q, 0.0), (*p, 0.0))         # bottom, -z


cap(plate[1:], plate[0])
cap(bridge[1:], bridge[0])
cap(pad + [pad[0]], (cx, 0.0))

for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1]):
    tri((x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, THICK))
    tri((x0, y0, 0.0), (x1, y1, THICK), (x0, y0, THICK))


def normal(p, q, r):
    u = [q[i] - p[i] for i in range(3)]
    v = [r[i] - p[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
         u[0] * v[1] - u[1] * v[0]]
    length = math.sqrt(sum(c * c for c in n))
    return [c / length for c in n]


out = (sys.argv[3] if len(sys.argv) > 3 else
       f'square{SQUARE:g}_circle_connector_r{R:g}_c{CENTER:g}.stl')
with open(out, 'w') as stl:
    stl.write('solid square_circle_connector\n')
    for f in facets:
        n = normal(*f)
        stl.write(f'  facet normal {n[0]:.7g} {n[1]:.7g} {n[2]:.7g}\n'
                  '    outer loop\n')
        for p in f:
            stl.write(f'      vertex {p[0]:.8g} {p[1]:.8g} {p[2]:.8g}\n')
        stl.write('    endloop\n  endfacet\n')
    stl.write('endsolid square_circle_connector\n')
print(f'wrote {out}: plate {SQUARE:g} mm, pad R{R:g}, centres {CENTER:g} '
      f'apart (gap {GAP:g}), '
      f'bridge {BRIDGE_W:g} x {THICK:g}, overall {cx + R + h:g} x {SQUARE:g} mm')
