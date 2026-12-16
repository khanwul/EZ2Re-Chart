"""Render the editable draft as a PNG beat chart."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import math
import os
import tempfile

import cv2
import numpy as np

from .chart_layout import (COLUMN_HEIGHT, COLUMN_MEASURES, KEY_COLORS, LANE_FILLS, MEASURE_RAIL,
                           chart_columns, fit_hold_columns, number_rail_width)
from .contracts import ratio, read_ratio
from .draft import beat_text
from .review import Item, TapPlacementItem, description, pending_items, witness_time
from .measure_grid import MeasureGrid
from .rhythm import DEFAULT_SUBDIVISIONS

IMAGE_NAME = 'chart.png'


def label(canvas, text, x, y, color=(208, 214, 222), size=.48):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _start_labels(draft, grid):
    """Lay out one fractional beat label per occupied row, including chords."""
    positions = defaultdict(set)
    if 'start_ticks_per_beat' in draft['projection']:
        for note in draft['notes']:
            if note['start_beat'] is not None:
                beat = read_ratio(note['start_beat'])
                positions[grid.column(beat, COLUMN_MEASURES)].add(beat)
    labels = defaultdict(list)
    slot_width = slots_needed = 0
    for block, beats in positions.items():
        base = grid.boundary(block * COLUMN_MEASURES)
        end = grid.boundary((block + 1) * COLUMN_MEASURES)
        # Nearby starts can occupy adjacent pixel rows. Stagger their labels
        # horizontally and keep the guide for each at its actual beat.
        last_rows = []
        for beat in sorted(beats, reverse=True):
            row = round(COLUMN_HEIGHT * (end - beat) / (end - base))
            caption = beat_text(ratio(beat))
            width = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, .38, 1)[0][0]
            slot = next((i for i, last in enumerate(last_rows) if row-last >= 14), len(last_rows))
            if slot == len(last_rows):
                last_rows.append(row)
            else:
                last_rows[slot] = row
            labels[block].append((row, slot, caption))
            slot_width = max(slot_width, width + 7)
        slots_needed = max(slots_needed, len(last_rows))
    return labels, slots_needed, slot_width


def chart_strips(draft, items):
    lanes = draft['metadata']['lane_count']
    grid = MeasureGrid(draft['projection'])
    lane_width = 36
    grid_top, grid_height = 32, COLUMN_HEIGHT
    grid_bottom = grid_top + grid_height
    blocks = defaultdict(list)
    def place(note, tag='', alternative=False):
        start = read_ratio(note['start_beat']) if note['start_beat'] is not None else None
        end = read_ratio(note['end_beat']) if note['end_beat'] is not None else None
        if start is None and end is None:
            return
        first = grid.column(start if start is not None else end, COLUMN_MEASURES, end=start is None)
        last = grid.column(end, COLUMN_MEASURES, end=True) if start is not None and end is not None else first
        if first < last:
            start, end, first, last = fit_hold_columns(start, end, first, last, lambda block: grid.boundary(block * COLUMN_MEASURES))
        # Distant endpoints of a manually entered hold need no intervening empty panels.
        indices = range(first, last + 1) if last - first < 256 else (first, last)
        for block in indices:
            blocks[block].append((note['lane'], start, end, tag, alternative))
    indexed = {item.note['id']: item for item in items.values() if isinstance(item, Item)}
    for note in draft['notes']:
        item = indexed.get(note['id'])
        place(note, f'{item.number}A' if item else '')
    for number, item in items.items():
        if isinstance(item, TapPlacementItem):
            for letter, notes in item.placements.items():
                for note in notes:
                    place(note, f'{number}{letter}', letter == 'B')
            continue
        for letter, other in item.options.items():
            if letter != 'A':
                place(other, f'{number}{letter}', True)

    ordered = list(chart_columns(blocks, len(grid.starts)))
    rail_width = number_rail_width(ordered, grid if grid.numbered else None)
    start_labels, slots, slot_width = _start_labels(draft, grid)
    panel = rail_width + lanes * lane_width + 10 + slots * slot_width

    # The score runs in one row. Place the review key to its right so that
    # adding measures or review choices extends the image horizontally.
    legend = []
    for item in items.values():
        if isinstance(item, TapPlacementItem):
            legend.extend(item.lines())
            continue
        for letter, candidate in item.options.items():
            seconds = witness_time(candidate)
            when = f'   video {seconds:.3f}s' if seconds is not None else ''
            legend.append(f'#{item.number}{letter}    lane {candidate["lane"]+1}    {description(candidate)}{when}')
    line_height = 25
    rows_per_column = grid_height // line_height
    legend_columns = []
    right_edge = len(ordered) * panel
    for offset in range(0, len(legend), rows_per_column):
        lines = legend[offset:offset + rows_per_column]
        x = right_edge + 16
        legend_columns.append((x, lines))
        right_edge = x + max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0]
                             for line in lines)
    width = max(720, right_edge + 14)

    def blank(height):
        return np.full((height, width, 3), (6, 8, 11), dtype=np.uint8)

    header = blank(70)
    label(header, f'{draft["bpm"]} BPM   |   {len(draft["notes"])} notes   |   {len(items)} to check',
          14, 28, size=.7)
    label(header, 'Read upwards, then move right.' if grid.numbered else
          'Read upwards, then move right.   Scale: beats', 14, 54)
    yield header

    if ordered or legend_columns:
        height = grid_bottom + 24 if ordered else grid_top + min(len(legend), rows_per_column) * line_height
        strip = blank(height)
        for column, block in enumerate(ordered):
            first_measure = block * COLUMN_MEASURES
            base = grid.boundary(first_measure)
            span = grid.boundary(first_measure + COLUMN_MEASURES) - base
            left = column * panel + 3 + rail_width
            right = left + lanes * lane_width

            def y(beat):
                return grid_bottom - round(grid_height * (beat-base)/span)

            for lane in range(lanes):
                x = left + lane * lane_width
                shade = LANE_FILLS[lane % 2]
                cv2.rectangle(strip, (x, grid_top), (x+lane_width-1, grid_bottom), shade, -1)
                cv2.line(strip, (x, grid_top), (x, grid_bottom), (54, 60, 68))
                label(strip, str(lane+1), x+12, grid_top-10, size=.48)

            # Keep guides for occupied subdivisions between quarter-beat lines.
            subdivisions = {p for _, start, end, *_ in blocks[block] for p in (start, end)
                            if p is not None and base <= p < base+span and p.denominator in DEFAULT_SUBDIVISIONS}
            for point in subdivisions:
                cv2.line(strip, (left, y(point)), (right-1, y(point)), (73, 83, 96))
            # Draw stronger lines last when several ticks share a pixel.
            for division, color in ((4, (73, 83, 96)), (1, (106, 118, 133))):
                first = math.ceil(base * division)
                stop = math.ceil((base + span) * division)
                if span * division > grid_height:
                    # Subpixel ticks cover consecutive rows even for very long measures.
                    rows = range(y(Fraction(stop - 1, division)), y(Fraction(first, division)) + 1)
                else:
                    rows = (y(Fraction(tick, division)) for tick in range(first, stop))
                for row in rows:
                    cv2.line(strip, (left, row), (right-1, row), color)
            rail = strip[:, left-rail_width:left]
            boundary_rows = {grid_top, grid_bottom}
            cv2.rectangle(rail, (0, grid_top), (rail_width-1, grid_bottom), MEASURE_RAIL, -1)
            for index in range(first_measure, first_measure + COLUMN_MEASURES):
                if not grid.visible(index):
                    continue
                beat = grid.boundary(index)
                position = y(beat)
                boundary_rows.add(position)
                caption = grid.label(index) if grid.numbered else str(beat)
                label_y = (position + y(grid.boundary(index+1))) // 2 if grid.numbered else position - 9
                (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, .4, 1)
                label(rail, caption, (rail_width-w)//2, label_y+h//2, (245, 247, 250), .4)
                cv2.line(rail, (0, position), (rail_width-1, position), (185, 191, 200))
                cv2.line(strip, (left, position), (right-1, position), (158, 168, 180))
            if grid.visible(first_measure + COLUMN_MEASURES):
                cv2.line(rail, (0, grid_top), (rail_width-1, grid_top), (185, 191, 200))
                cv2.line(strip, (left, grid_top), (right-1, grid_top), (158, 168, 180))

            markers = defaultdict(list)
            for lane, start, end, tag, alternative in blocks[block]:
                x = left + lane * lane_width + 1
                top = y(min(base+span, end)) if end is not None else grid_top
                bottom = y(max(base, start)) if start is not None else grid_bottom
                color = KEY_COLORS[lane % 2]
                if tag:
                    color = (106, 226, 208) if alternative else (255, 199, 86)
                if start is not None and end is not None:
                    body = tuple(round(channel * .72) for channel in color)
                    if alternative:
                        # An outlined continuation has no end cap at the column break.
                        for side in (x+5, x+lane_width-8):
                            cv2.line(strip, (side, top), (side, bottom), body)
                    else:
                        cv2.rectangle(strip, (x+5, top), (x+lane_width-8, bottom), body, -1)
                for point, is_tail in ((start, False), (end, True)):
                    if point is None:
                        continue
                    in_column = base < point <= base+span if is_tail else base <= point < base+span
                    if in_column:
                        position = y(point)
                        # Paint caps inward so a short hold ends at its observed row.
                        cap_top = position if is_tail else max(top, position-3)
                        cap_bottom = min(bottom, position+3) if is_tail and position not in boundary_rows else position
                        cv2.rectangle(strip, (x, cap_top), (x+lane_width-3, cap_bottom),
                                      color, 1 if alternative else -1)
                        if tag:
                            markers[x, position].append(tag)
            for (x, position), tags in markers.items():
                numbers = dict.fromkeys(tag.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for tag in tags)
                caption = tags[0] if len(tags) == 1 else '/'.join(numbers)
                label(strip, caption, x, position-8, (255, 233, 150), .48)
            for row, slot, caption in start_labels[block]:
                position = grid_top + row
                x = right + 5 + slot * slot_width
                cv2.line(strip, (x-4, position), (x-2, position), (123, 137, 154))
                label(strip, caption, x, position+4, (182, 194, 208), .38)
        for x, lines in legend_columns:
            for row, line in enumerate(lines):
                label(strip, line, x, grid_top + row * line_height)
        yield strip
    if items:
        strip = blank(36)
        hint = ('Choose A or B for the tap group, or leave it open. X removes individual notes.'
                if any(isinstance(item, TapPlacementItem) for item in items.values()) else
                'Choose a letter to keep that note, or X to remove it.  ? = unknown beat.')
        label(strip, hint, 16, 22)
        yield strip


def write_picture(path, draft):
    """Publish the RGB chart only after OpenCV finishes encoding the PNG."""
    path = Path(path)
    items = pending_items(draft)
    chart = np.vstack(list(chart_strips(draft, items)))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / IMAGE_NAME
        if not cv2.imwrite(str(staged), cv2.cvtColor(chart, cv2.COLOR_RGB2BGR)):
            raise OSError('could not encode the chart image')
        os.replace(staged, path)
    return len(items)
