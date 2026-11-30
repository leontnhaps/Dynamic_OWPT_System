"""Shared OOK frame envelope and reproducible speed-test payloads."""
import math
import random
from typing import NamedTuple
from common.laser_pattern import pattern_settings

VERSION = 'ook-test-v2'
THRESHOLD_BITS = '0000000011111111'
SYNC_WORD = '1111100110101'
HEADER = THRESHOLD_BITS + SYNC_WORD
PAYLOAD_BITS = 32
TRAILING_ZEROS = '0000'
LEGACY_RULES = dict(version='ook-test-v1', header=HEADER, payload_bits=PAYLOAD_BITS,
             decision_phase=0.5, nearest_sample_window_bits=0.25,
             min_contrast_adc=6, max_header_errors=1,
             threshold='midpoint of median OFF/ON training samples',
             sync='minimum normalized header error; payload excluded',
             missing='no interpolation; missing decision sample is an erasure')
RULES = dict(LEGACY_RULES, version=VERSION,
             sync='header acquisition then median transition phase; payload excluded',
             edge_search_window_bits=0.55,
             clock='configured bit period; phase from header transition brackets only')

class HistoricalCondition(NamedTuple):
    blocks: int
    bit_errors: int
    correct_blocks: int


# Archived Arduino values for the seven displayed periods (ms), M4-4 issue #39.
# All payload bits in these conditions were decided.
PRESENTATION_REFERENCE = {
    100: HistoricalCondition(10, 0, 10), 50: HistoricalCondition(10, 0, 10),
    30: HistoricalCondition(10, 0, 10), 20: HistoricalCondition(30, 0, 30),
    15: HistoricalCondition(30, 0, 30), 14: HistoricalCondition(30, 1, 29),
    12: HistoricalCondition(30, 19, 17),
}
PI_RECEIVER = 'pi_ina219_ssh'
PI_DECODER = 'ook-header-ls-point-mean-1'
PI_TRIALS_PER_RATE = 30
PI_COMPARISON_PRESET = 'm6-4-pi-7rates-30each'
PI_LIMIT_PRESET = 'm6-4-pi-speed-limit-v1'
PI_LIMIT_PERIODS = (12, 10, 8, 6, 5)
PI_LIMIT_SAMPLE_MS = 2
DEFAULT_SEED = 20261028


def make_frame(payload, *, payload_bits=PAYLOAD_BITS):
    """Wrap a payload with the shared optical header and trailer."""
    if not isinstance(payload, str) or len(payload) != payload_bits or set(payload) - {'0', '1'}:
        raise ValueError(f'OOK payload must contain exactly {payload_bits} bits.')
    return HEADER + payload + TRAILING_ZEROS


def interval_value(value):
    text = str(value).strip()
    if not text.isascii() or not text.isdigit() or not 1 <= int(text) <= 1000:
        raise ValueError('측정 간격은 1~1000 ms 정수로 입력하세요.')
    return int(text)


def number_list(text, integer=False):
    parts = text.replace(' ', '').split(',')
    if not parts or any(not x for x in parts):
        raise ValueError('쉼표로 구분한 값을 입력하세요. 예: 100,50,30,20,15,10,5')
    values = [interval_value(x) if integer else float(x) for x in parts]
    if any(not math.isfinite(x) or x <= 0 or x > 5000 for x in values):
        raise ValueError('비트 시간은 0 초과~5000 ms입니다.')
    if len(set(values)) != len(values):
        raise ValueError('중복된 조건을 제거하세요.')
    return values


def make_plan(bit_times, sample_times, blocks, seed, pattern='random', mode='sweep', note=''):
    periods = [1000] if mode == 'step' else bit_times
    counts = blocks if isinstance(blocks, dict) else dict.fromkeys(periods, blocks)
    if set(counts) != set(periods):
        raise ValueError('각 비트 시간에 대응하는 반복 횟수가 필요합니다.')
    if not counts or any(type(count) is not int or not 1 <= count <= 1000 for count in counts.values()):
        raise ValueError('조건별 반복은 1~1000회입니다.')
    if len(sample_times) * sum(counts.values()) > 10000:
        raise ValueError('한 실험은 최대 10000회입니다. 조건을 나누어 실행하세요.')
    if pattern not in ('random', 'alternating', 'runs') or mode not in ('sweep', 'step'):
        raise ValueError('Unknown experiment mode/pattern')
    rng = random.Random(seed)
    trials = []
    for sample_ms in sample_times:
        interval_value(sample_ms)
        conditions = [(bit_ms, n) for bit_ms in periods for n in range(counts[bit_ms])]
        for bit_ms, n in conditions:
            payload = (''.join(str(rng.randrange(2)) for _ in range(PAYLOAD_BITS)) if pattern == 'random'
                       else ('10' * 16 if pattern == 'alternating' else '00001111' * 4))
            bits = '010' if mode == 'step' else make_frame(payload)
            settings = pattern_settings(dict(bits=bits, bit_ms=bit_ms, repeats=1))
            trials.append(dict(settings=settings, sample_ms=sample_ms, mode=mode, pattern=pattern,
                               payload=None if mode == 'step' else payload, repeat_index=n,
                               # Randomize launch relative to sampling. This is a requested PC delay,
                               # not a measured or synchronized phase of Arduino/Pi clocks.
                               launch_delay_ms=100 + rng.random() * max(50, sample_ms)))
    rng.shuffle(trials)
    return dict(schema_version=1, rules=RULES, seed=seed, note=note, mode=mode, pattern=pattern,
                timing_note='Random launch delay does not establish a known Tx/Rx phase.', trials=trials)


def make_pi_comparison_plan(seed, note=''):
    plan = make_plan(list(PRESENTATION_REFERENCE), [5], PI_TRIALS_PER_RATE, seed, note=note)
    plan.update(preset=PI_COMPARISON_PRESET, reference='M4-4 issue #39',
                receiver=PI_RECEIVER, decoder_version=PI_DECODER)
    return plan


def make_pi_limit_plan(periods, sample_ms, seed=DEFAULT_SEED, note=''):
    """Vary the transmitter's bit length at one independently specified Rx sampling interval."""
    text = periods if isinstance(periods, str) else ','.join(str(period) for period in periods)
    periods = number_list(text)
    sample_ms = interval_value(sample_ms)
    plan = make_plan(periods, [sample_ms], PI_TRIALS_PER_RATE, seed, note=note)
    plan.update(preset=PI_LIMIT_PRESET, receiver=PI_RECEIVER, decoder_version=PI_DECODER)
    return plan
