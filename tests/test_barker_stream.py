import math
import random
import unittest

from common.angle_demo import ANGLE_PAYLOAD_BITS, BIT_MS, encode_angles
from common.ook_experiment import SYNC_WORD, THRESHOLD_BITS, TRAILING_ZEROS
from common.ook_frame_decode import BarkerStreamDecoder


PAYLOAD = f'{103:08b}{20:06b}'
COMMAND = encode_angles(103, 20)


def waveform(bits, *, phase=173.31, start=0, stop=None, high=4.7, drops=()):
    """INA219-like 1 ms timestamps, quantized voltage and ambient flicker."""
    rng = random.Random(35)
    if stop is None:
        stop = phase + len(bits) * BIT_MS + 73
    for ms in range(start, math.ceil(stop)):
        t = ms + rng.uniform(-.24, .24)
        if any(a <= t < b for a, b in drops):
            continue
        index = math.floor((t - phase) / BIT_MS)
        on = 0 <= index < len(bits) and bits[index] == '1'
        voltage = (high if on else 1.4) + .09 * math.sin(2 * math.pi * .12 * t)
        yield 7_241_923 + t / 1000, round(voltage / .004) * .004


def receive(samples):
    decoder = BarkerStreamDecoder(BIT_MS, payload_bits=ANGLE_PAYLOAD_BITS)
    return [payload for t, v in samples if (payload := decoder.feed(t, v)) is not None]


class BarkerStreamTests(unittest.TestCase):
    def test_arrival_phase_and_immediate_repeat(self):
        other = encode_angles(180, 35)
        for phase in (180.1, 181.2, 182.3, 183.4, 184.5, 185.6, 186.7, 187.8):
            with self.subTest(phase=phase):
                stream = COMMAND * 2 + other
                self.assertEqual(receive(waveform(stream, phase=phase)),
                                 [PAYLOAD, PAYLOAD, f'{180:08b}{35:06b}'])

    def test_missing_or_unusable_training_does_not_acquire(self):
        self.assertEqual(COMMAND, THRESHOLD_BITS + SYNC_WORD + PAYLOAD + TRAILING_ZEROS)
        suffix = SYNC_WORD + PAYLOAD + TRAILING_ZEROS
        for training in ('', '0' * 16, '10' * 8, '0' * 15 + '1'):
            with self.subTest(training=training):
                self.assertEqual(receive(waveform(training + suffix)), [])

    def test_training_threshold_controls_both_sync_and_payload(self):
        for training_on, sync_on, data_on, expected in (
            (3.0, 5.0, 2.6, [PAYLOAD]),  # 2.6 V is above the 2 V training midpoint.
            (5.0, 2.5, 2.5, []),         # Barker highs do not reach the 3 V midpoint.
        ):
            with self.subTest(training_on=training_on):
                levels = ([training_on] * len(THRESHOLD_BITS) + [sync_on] * len(SYNC_WORD)
                          + [data_on] * (len(PAYLOAD) + len(TRAILING_ZEROS)))
                signal = [on if bit == '1' else 1.0 for bit, on in zip(COMMAND, levels)]
                volts = [1.0] * 77 + [v for v in signal for _ in range(BIT_MS)] + [1.0] * 56
                self.assertEqual(receive((ms / 1000, v) for ms, v in enumerate(volts)), expected)

    def test_single_spike_cannot_calibrate_an_on_level(self):
        training = [1.0] * 8 + [1.04] * 7 + [1.8]
        rest = [1.8 if bit == '1' else 1.0 for bit in SYNC_WORD + PAYLOAD + TRAILING_ZEROS]
        volts = [1.0] * 77 + [v for v in training + rest for _ in range(BIT_MS)] + [1.0] * 56
        self.assertEqual(receive((ms / 1000, v) for ms, v in enumerate(volts)), [])

    def test_rejects_corrupt_sync_tail_partial_frames_and_recovers(self):
        for bit in (19, 22, 28, len(COMMAND)-4, len(COMMAND)-1):
            broken = COMMAND[:bit] + str(1 - int(COMMAND[bit])) + COMMAND[bit+1:]
            self.assertEqual(receive(waveform(broken + COMMAND)), [PAYLOAD], bit)
        self.assertEqual(receive(waveform(COMMAND, stop=173.31 + (len(COMMAND)-3) * BIT_MS)), [])
        for bit in (18, 35, len(COMMAND)-2):
            gap = 173.31 + bit * BIT_MS
            samples = waveform(COMMAND * 2, drops=[(gap, gap + 14)])
            self.assertEqual(receive(samples), [PAYLOAD], bit)

    def test_idle_flicker_drift_and_low_contrast_do_not_decode(self):
        self.assertEqual(receive(waveform('', stop=10_000)), [])
        self.assertEqual(receive(waveform('00110101' * 80)), [])
        rng = random.Random(349)
        self.assertEqual(receive((i / 1000, 1.2 + i * .00003 + rng.uniform(-.008, .008))
                                 for i in range(6000)), [])


if __name__ == '__main__':
    unittest.main()
