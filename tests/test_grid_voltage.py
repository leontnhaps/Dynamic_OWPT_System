import unittest
from unittest.mock import Mock

from Tx.Controller.grid_voltage import GridVoltage


class GridVoltageTests(unittest.TestCase):
    def setUp(self):
        self.rx = Mock()
        self.window = GridVoltage(self.rx, 0.1)
        self.rx.send.assert_called_once_with('raw 5', self.window.token)
        self.event('started', interval_ms=5)

    def event(self, kind, **kwargs):
        return self.window.accept(dict(kind=kind, token=self.window.token, **kwargs))

    def sample(self, seq, code=250):
        return self.event('sample', seq=seq, rx_monotonic_ns=seq * 5_000_000, bus_raw=code)

    def test_uses_receiver_clock_and_waits_for_stop_before_accepting_window(self):
        self.window.accept(dict(kind='sample', token='previous_pose'))
        for seq in range(5, 25):
            if seq != 7:
                self.assertIsNone(self.sample(seq))
        self.assertIsNone(self.sample(25, 400))
        self.rx.send.assert_called_with('stop', self.window.token)
        self.assertIsNone(self.sample(26, 400))
        stats, samples = self.event('stopped')
        self.assertEqual(len(samples), 19)
        self.assertEqual(stats['mean_v'], 1.0)
        self.assertEqual(stats['max_gap_ns'], 10_000_000)
        self.assertEqual(stats['seq_changes'], {0: 5, 2: 8})
        self.assertEqual(stats['window_end_ns'], 125_000_000)
        self.assertIsNone(self.event('stopped'))

    def test_rejects_incomplete_window(self):
        self.sample(0)
        self.sample(20)
        with self.assertRaises(ValueError):
            self.event('stopped')

    def test_cancelled_capture_cannot_commit_late_samples(self):
        with self.assertRaises(ValueError):
            self.sample(0, 8191)
        self.window.cancel()
        self.rx.send.assert_called_with('stop', self.window.token)
        self.assertIsNone(self.sample(1))
        self.assertIsNone(self.event('stopped'))
