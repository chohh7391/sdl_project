#!/usr/bin/env python3
"""Two A4 pages of tag36h11: the six-tag calibration board, and beakers A, B and C.

    APRILTAG_LIB=/opt/ros/humble/lib/x86_64-linux-gnu/libapriltag.so.3 \\
        python3 make_beaker_tags.py prescaled|actual [--beakers-only] [OUT.pdf]

Page 1 is cho_camera_calibration's board (targets/make_tag_board.py): ids 10-15,
70 mm squares on an 87.5 mm pitch, two columns by three rows, corner crosses,
centred on the page. Its geometry is config/tag_board_70mm.yaml's, so nothing
about it changes here.

Page 2 is the three round-two beakers (ros2_cell_ws sdl_cell_tasks
config/perception/three_beakers.yaml):

    A = beaker1 = id 0      B = beaker2 = id 1      C = beaker3 = id 2

each a 70 mm square on its 87.5 mm plate (one white cell all round), with
corner crosses to cut on. The plate goes on hardware/tag_mount's 88 mm square
(square88_circle_connector_r20_c110.stl), the tag's PRINTED BOTTOM EDGE
towards the bridge and the beaker: that is the [0, -0.110, 0] grasp offset in
the table above. The note under each plate says so and is cut away with the
margin.

`prescaled` is for this PC's printer, which fits A4 into 91.92 % of itself:
everything is drawn 1/0.91919 larger so the print lands at 70 mm (see
make_tag_board.py). `actual` is drawn at size, for a printer set to 100 %.
Either way, measure the ruler and a square after printing.

`--beakers-only` writes page 2 alone (tag36h11_beakers_123_a4*.pdf), headed by
the perception names beaker1/2/3, for reprinting the beaker tags without the
board.

Vector cells, not a bitmap, and the bits come from libapriltag itself, as in
make_tag_board.py.
"""
import ctypes
import os
import sys

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas


class Family(ctypes.Structure):
    _fields_ = [
        ('ncodes', ctypes.c_uint32),
        ('codes', ctypes.POINTER(ctypes.c_uint64)),
        ('width_at_border', ctypes.c_int),
        ('total_width', ctypes.c_int),
        ('reversed_border', ctypes.c_bool),
        ('nbits', ctypes.c_uint32),
        ('bit_x', ctypes.POINTER(ctypes.c_uint32)),
        ('bit_y', ctypes.POINTER(ctypes.c_uint32)),
        ('h', ctypes.c_uint32),
        ('name', ctypes.c_char_p),
        ('impl', ctypes.c_void_p),
    ]


_lib = ctypes.CDLL(os.environ.get('APRILTAG_LIB', 'libapriltag.so.3'))
_lib.tag36h11_create.restype = ctypes.POINTER(Family)
FAMILY = _lib.tag36h11_create().contents


def bitmap(tag_id):
    """total_width x total_width, 0 = black, 1 = white (make_tag_board.bitmap)."""
    fam = FAMILY
    size = fam.total_width
    border = (size - fam.width_at_border) // 2
    img = np.ones((size, size), dtype=np.uint8)
    img[border:border + fam.width_at_border, border:border + fam.width_at_border] = 0
    if fam.reversed_border:
        img[border:border + fam.width_at_border, border:border + fam.width_at_border] = 1
        inner = border + 1
        img[inner:size - inner, inner:size - inner] = 0
    code = fam.codes[tag_id]
    for bit in range(fam.nbits):
        img[border + fam.bit_y[bit], border + fam.bit_x[bit]] = (code >> (fam.nbits - 1 - bit)) & 1
    return img


ARGS = sys.argv[1:]
ONLY_BEAKERS = '--beakers-only' in ARGS
ARGS = [a for a in ARGS if a != '--beakers-only']
MODE = ARGS[0] if ARGS else ''
if MODE not in ('prescaled', 'actual'):
    sys.exit(__doc__)
#: What the printer does to the page: this PC's driver shrinks A4 to 273/297
#: (measured twice, make_tag_board.py); 1 for a printer at 100 %.
DRIVER_SCALE = 273.0 / 297.0 if MODE == 'prescaled' else 1.0
PRE = 1.0 / DRIVER_SCALE

# ------------------------------------------------- everything below is PRINTED mm
TAG_MM = 70.0
CELLS = FAMILY.total_width              # 10
CELL_MM = TAG_MM / FAMILY.width_at_border   # 8.75
PLATE_MM = CELL_MM * CELLS              # 87.5
MARK_MM = 2.0
RULER_MM = 100.0
PAGE_W, PAGE_H = 210.0 * DRIVER_SCALE, 297.0 * DRIVER_SCALE   # the page as it prints

BOARD_IDS = [[10, 11], [12, 13], [14, 15]]     # rows, top to bottom
BEAKERS = [('A', 'beaker1', 0), ('B', 'beaker2', 1), ('C', 'beaker3', 2)]
SCALE_NOTE = ('PRE-SCALED for a printer that shrinks A4 to %.2f%%: print it that way, NOT at 100%%.'
              % (100 * DRIVER_SCALE) if MODE == 'prescaled' else
              'ACTUAL SIZE: print at 100% (no fit-to-page, no scaling).')


def d(printed):
    return printed * PRE


def draw_tag(pdf, tag_id, x, y):
    """One tag, plate lower-left at PRINTED (x, y); black cells only."""
    grid, cell = bitmap(tag_id), d(CELL_MM)
    for row in range(CELLS):
        for col in range(CELLS):
            if not grid[row][col]:
                pdf.rect((d(x) + col * cell) * mm, (d(y) + (CELLS - 1 - row) * cell) * mm,
                         cell * mm, cell * mm, stroke=0, fill=1)


def corner_marks(pdf, x, y, w, h):
    pdf.setLineWidth(0.3)
    for cx, cy in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
        pdf.line(d(cx - MARK_MM) * mm, d(cy) * mm, d(cx + MARK_MM) * mm, d(cy) * mm)
        pdf.line(d(cx) * mm, d(cy - MARK_MM) * mm, d(cx) * mm, d(cy + MARK_MM) * mm)


def ruler(pdf, x, y, vertical):
    """RULER_MM once printed, from PRINTED (x, y), up the page or along it."""
    pdf.setLineWidth(0.3)
    end = (x, y + RULER_MM) if vertical else (x + RULER_MM, y)
    pdf.line(d(x) * mm, d(y) * mm, d(end[0]) * mm, d(end[1]) * mm)
    for step in range(0, int(RULER_MM) + 1, 10):
        tick = 1.8 if step % 50 == 0 else 1.1
        if vertical:
            pdf.line(d(x) * mm, d(y + step) * mm, d(x + tick) * mm, d(y + step) * mm)
        else:
            pdf.line(d(x + step) * mm, d(y) * mm, d(x + step) * mm, d(y + tick) * mm)


def text(pdf, x, y, body, size=6.0, font='Helvetica', limit=None, rotate=False):
    width = pdf.stringWidth(body, font, size) / mm
    if limit is not None and width > d(limit):
        raise SystemExit('text is %.1f mm against %.1f: %s' % (width, d(limit), body[:60]))
    pdf.saveState()
    pdf.translate(d(x) * mm, d(y) * mm)
    if rotate:
        pdf.rotate(90)
    pdf.setFont(font, size)
    pdf.drawString(0, 0, body)
    pdf.restoreState()


def board_page(pdf):
    cols, rows = len(BOARD_IDS[0]), len(BOARD_IDS)
    width, height = cols * PLATE_MM, rows * PLATE_MM
    x0, y0 = (PAGE_W - width) / 2.0, (PAGE_H - height) / 2.0
    for r, row in enumerate(BOARD_IDS):
        for c, tag_id in enumerate(row):
            draw_tag(pdf, tag_id, x0 + c * PLATE_MM, y0 + (rows - 1 - r) * PLATE_MM)
    corner_marks(pdf, x0, y0, width, height)
    # A 262.5 mm block leaves no footer: the legend and the ruler run up the margins.
    side = (PAGE_W - width) / 2.0
    text(pdf, side - 6.2, y0, '%.0f mm AFTER PRINTING - measure this first' % RULER_MM,
         limit=height, rotate=True)
    ruler(pdf, side - 4.0, y0, vertical=True)
    text(pdf, x0 + width + 2.3, y0, SCALE_NOTE, limit=height, rotate=True)
    text(pdf, x0 + width + 4.8, y0,
         'tag36h11 ids 10-15 row-major from top-left. printed mm: square %.1f, plate %.1f, '
         'pitch %.1f, corner marks %.1f x %.1f. set tag_size from the MEASURED square.'
         % (TAG_MM, PLATE_MM, PLATE_MM, width, height), limit=height, rotate=True)
    pdf.showPage()


def beaker_page(pdf):
    """A and B side by side, C under A; the legend beside C, the ruler under all."""
    gap_x, label_h, note_h, gap_y = 10.0, 7.0, 5.0, 4.0
    width = 2 * PLATE_MM + gap_x
    x0 = (PAGE_W - width) / 2.0
    top = PAGE_H - 5.0
    row_h = label_h + PLATE_MM + note_h + gap_y
    places = {'A': (x0, top - label_h - PLATE_MM),
              'B': (x0 + PLATE_MM + gap_x, top - label_h - PLATE_MM),
              'C': (x0, top - row_h - label_h - PLATE_MM)}
    for letter, name, tag_id in BEAKERS:
        x, y = places[letter]
        draw_tag(pdf, tag_id, x, y)
        corner_marks(pdf, x, y, PLATE_MM, PLATE_MM)
        heading = ('%s   (beaker %s, tag36h11 id %d)' % (name, letter, tag_id) if ONLY_BEAKERS else
                   'Beaker %s   (%s, tag36h11 id %d)' % (letter, name, tag_id))
        text(pdf, x, y + PLATE_MM + 2.5, heading, size=10.0, font='Helvetica-Bold', limit=PLATE_MM)
        text(pdf, x, y - 4.0, 'this edge (printed bottom) -> bridge / beaker side of the mount',
             size=5.5, limit=PLATE_MM)
    # The legend, in the free quarter beside C.
    lx, ly = places['B'][0], places['C'][1] + PLATE_MM - 4.0
    lines = [
        ('Helvetica-Bold', 'beaker1, beaker2, beaker3 tags' if ONLY_BEAKERS else 'Beaker tags A, B, C'),
        ('Helvetica', SCALE_NOTE[:SCALE_NOTE.index(':') + 1]),
        ('Helvetica', SCALE_NOTE[SCALE_NOTE.index(':') + 2:]),
        ('Helvetica', 'Printed: square %.1f mm, plate %.1f mm.' % (TAG_MM, PLATE_MM)),
        ('Helvetica', 'Cut on the corner marks: the plate fits the'),
        ('Helvetica', '88 mm square of hardware/tag_mount'),
        ('Helvetica', '(square88_circle_connector_r20_c110.stl).'),
        ('Helvetica', 'Printed bottom edge towards the bridge,'),
        ('Helvetica', 'i.e. towards the beaker on the round pad.'),
        ('Helvetica', 'Measure the ruler below and one square'),
        ('Helvetica', 'before use; set tag_size from the square.'),
    ]
    for k, (font, body) in enumerate(lines):
        text(pdf, lx, ly - 5.0 * k, body, size=7.0, font=font, limit=PLATE_MM)
    ry = places['C'][1] - note_h - 9.0
    text(pdf, x0, ry + 3.0, '%.0f mm AFTER PRINTING - measure this first' % RULER_MM, size=6.0)
    ruler(pdf, x0, ry, vertical=False)
    if d(ry - 2.0) < 0:
        raise SystemExit('the beaker page does not fit')
    pdf.showPage()


out = ARGS[1] if len(ARGS) > 1 else (
    'tag36h11_%s_a4%s.pdf' % ('beakers_123' if ONLY_BEAKERS else 'board_beakers_ABC',
                              '' if MODE == 'prescaled' else '_actual_size'))
pdf = canvas.Canvas(out, pagesize=A4)
pdf.setTitle('tag36h11 70 mm %s, %s' % (
    'beaker1 beaker2 beaker3 (ids 0 1 2)' if ONLY_BEAKERS else 'board + beakers A B C',
    'pre-scaled %.2f%%' % (100 * DRIVER_SCALE) if MODE == 'prescaled' else 'actual size'))
if not ONLY_BEAKERS:
    board_page(pdf)
beaker_page(pdf)
pdf.save()
print('wrote %s (%s): tags drawn %.2f mm to print %.1f mm' % (out, MODE, d(TAG_MM), TAG_MM))
