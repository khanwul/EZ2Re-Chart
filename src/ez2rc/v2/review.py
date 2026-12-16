"""Stable numbered decisions shared by the chart, photos and CLI."""
from collections import defaultdict
from dataclasses import dataclass

from .contracts import ratio, read_ratio
from .draft import beat_text, change_note, choose_tap_placement, start_choices


@dataclass
class Item:
    number: int
    note: dict
    options: dict

    def frame_note(self, letter, side):
        return self.options.get(letter)

    def photo_notes(self):
        return self.options.items()


@dataclass
class TapPlacementItem:
    number: int
    placements: dict

    def lines(self):
        early, late = (self.placements[letter][0]['start_beat'] for letter in ('A', 'B'))
        shift = read_ratio(late) - read_ratio(early)
        yield f'#{self.number}    {len(self.placements["A"])} taps. B is {shift} beat later than A.'
        for letter, notes in self.placements.items():
            lanes = defaultdict(list)
            for note in notes:
                lanes[read_ratio(note['start_beat'])].append(note['lane'] + 1)
            for beat in sorted(lanes):
                numbers = ', '.join(str(lane) for lane in sorted(lanes[beat]))
                yield f'#{self.number}{letter}    beat {beat_text(ratio(beat))}    lanes {numbers}'

    def frame_note(self, letter, side):
        notes = self.placements.get(letter)
        if notes:
            return next((n for n in notes if (n['evidence'].get(side or 'start') or {}).get('witnesses')),
                        notes[0])

    def photo_notes(self):
        # Both placements refer to the same observed footprints.
        return (('A/B', note) for note in self.placements['A'])


def option_letter(index):
    """A ... W, Y, Z, AA ... (X is reserved for removing a note)."""
    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWYZ'
    result = ''
    while True:
        index, digit = divmod(index, len(alphabet))
        result = alphabet[digit] + result
        if not index:
            return result
        index -= 1


def pending_items(draft):
    automatic = draft['automatic']
    by_event = defaultdict(list)
    selected_count = defaultdict(int)
    for row in automatic['notes']:
        selected_count[row['evidence'].get('event_id')] += 1
    for row in automatic['alternatives']:
        event = row['evidence'].get('event_id')
        if event is not None:
            by_event[event].append(row)
    current = {row['id']: row for row in draft['notes']}
    pairs = draft['projection'].get('tap_placements', {})
    if any(row != current.get(row['id']) for row in automatic['notes'] if row['id'] in pairs):
        pairs = {}  # A manual edit breaks the group. Keep the other taps individually accessible.
    items = {}
    number = 0
    group_shown = False
    for original in automatic['notes']:
        event = original['evidence'].get('event_id')
        alternatives = by_event.get(event, []) if selected_count[event] == 1 else []
        timing = draft['projection'].get('timing_choices', {}).get(original['id'], [])
        if original['status'] != 'unresolved' and not original['issues'] and not alternatives and not timing:
            continue
        number += 1  # Allocate before filtering completed decisions.
        note = current.get(original['id'])
        if note is None or note['status'] == 'reviewed':
            continue
        if note['id'] in pairs:
            if not group_shown:
                placements = {letter: [{**current[key], 'start_beat': pair[i]} for key, pair in pairs.items()]
                              for i, letter in enumerate(('A', 'B'))}
                items[number] = TapPlacementItem(number, placements)
                group_shown = True
            continue
        options = {'A': note}
        for index, other in enumerate(sorted(alternatives, key=lambda r: r['id']), 1):
            if other['id'] not in current:
                options[option_letter(index)] = other
        for index, beats in enumerate(timing, len(alternatives) + 1):
            if any(beats[key] != note[key] for key in ('start_beat', 'end_beat')):
                options[option_letter(index)] = {**note, **beats}
        # Append grid choices after the letters already allocated to physical and timing alternatives.
        index = len(alternatives) + len(timing) + 1
        for candidate in list(options.values()):
            for start in start_choices(candidate):
                options[option_letter(index)] = {**candidate, 'start_beat': start}
                index += 1
        items[number] = Item(number, note, options)
    return items


def decide(draft, item, letter, fields):
    if isinstance(item, TapPlacementItem):
        if fields or letter not in item.placements:
            raise ValueError('Choose A or B to place all taps together, or leave the item open.')
        return choose_tap_placement(draft, letter)
    identity = item.note['id']
    if letter == 'X':
        if fields:
            raise ValueError('Omit beat values when removing a note.')
        return change_note(draft, 'delete', identity=identity)
    if letter not in item.options:
        raise ValueError('Enter a choice shown in the chart image.')
    candidate = item.options[letter]
    for side in ('start', 'end') if candidate['type'] == 'longnote' else ('start',):
        key = side + '_beat'
        if fields.get(key, candidate[key]) is None:
            raise ValueError(f'Check the position and supply the beat with --{side}.')
    beats = {key: candidate[key] for key in ('start_beat', 'end_beat')}
    if candidate['id'] == identity:
        return change_note(draft, 'edit', identity=identity, fields={**beats, **fields}, confirm=True)
    removed = change_note(draft, 'delete', identity=identity)
    return change_note(removed, 'adopt', identity=candidate['id'], fields={**beats, **fields}, confirm=True)


def description(note):
    start = beat_text(note['start_beat'])
    if note['type'] == 'tap':
        return f'tap {start}'
    return f'hold {start} -> {beat_text(note["end_beat"])}'


def witness_time(note):
    for side in ('start', 'end'):
        witnesses = (note['evidence'].get(side) or {}).get('witnesses', [])
        if witnesses:
            return witnesses[0]['timestamp_ms'] / 1000
    return None
