import json
import socket
import threading
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from common.angle_demo import encode_angles, payload_from_frame
from Rx.angle_demo import Receiver, ServoWrites
from Rx.angle_session import ReceiverEvents, receive_sessions, set_local_mode
from Rx.arc_bench import PanTilt


class ObserverTests(unittest.TestCase):
    def test_optical_frame_between_observers_is_replayed_without_a_second_move(self):
        # Exercise the real socket protocol, decoder and servo write path with fake I²C.
        events = ReceiverEvents()
        sensor = Mock()
        sensor.configured.side_effect = nullcontext
        bus = Mock()
        bus.write.side_effect = len
        rx = Receiver(PanTilt(bus, ServoWrites(maxlen=2)), events.emit, lambda: nullcontext(sensor), lambda: 0)
        bits = encode_angles(71, 11)
        samples = iter(int(bit) for bit in '000' + bits + '0000' for _ in range(8))
        t = 0
        applied = threading.Event()
        tick = rx.tick

        def sample_while_disconnected():
            nonlocal t
            if rx.continuous_active and events.output is None and not applied.is_set():
                level = next(samples, 0)
                t += 1_000_000
                rx.on_sample(kind='sample', rx_monotonic_ns=t, seq=t // 1_000_000,
                             bus_raw=1000 if level else 260)
                if t % 8_000_000 == 0:
                    rx.continuous_worker.batches.join()
            tick()
            if events.last is not None:
                applied.set()

        rx.tick = sample_while_disconnected
        rx.wait_seconds = lambda: 0 if rx.continuous_active and events.output is None and not applied.is_set() else .05
        failures = []
        with socket.socket() as listener, patch('Rx.angle_session.same_user', return_value=True):
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            address = listener.getsockname()

            def run():
                try:
                    first, _ = listener.accept()
                    receive_sessions(listener, first, rx, events)
                except Exception as exc:
                    failures.append(exc)

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            with socket.create_connection(address, timeout=3) as first:
                set_local_mode(first, True)
            self.assertTrue(applied.wait(4), failures)
            writes = bus.write.call_count
            with socket.create_connection(address, timeout=3) as second, second.makefile('rb') as replies:
                self.assertEqual(json.loads(replies.readline()),
                                 dict(kind='ready', angle_payload_bits=14, continuous_active=True,
                                      continuous_token=events.last['token']))
                replay = json.loads(replies.readline())
                self.assertTrue(replay['replay'])
                self.assertEqual((replay['kind'], replay['pan'], replay['tilt'], replay['rx_payload_bits']),
                                 ('continuous_applied', 71, 11, payload_from_frame(bits)))
                self.assertEqual(bus.write.call_count, writes)
                # Wi-Fi can leave the old pipe open even after a fresh SSH connects.
                with socket.create_connection(address, timeout=3) as third:
                    set_local_mode(third, False)
                    self.assertEqual(replies.readline(), b'')
            worker.join(4)
            self.assertFalse(worker.is_alive())
            self.assertEqual(failures, [])
