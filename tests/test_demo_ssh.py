import os
import json
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from Tx.Controller.demo_ssh import DemoSsh, receiver_archive
from common.angle_demo import encode_angles, payload_from_frame


class DemoSshTests(unittest.TestCase):
    def setUp(self):
        self.rx = DemoSsh.__new__(DemoSsh)
        self.rx.connected = False
        self.rx.commands = queue.Queue()
        self.rx.events = queue.Queue()
        self.rx.stopping = threading.Event()

    def test_incompatible_receiver_cannot_become_ready(self):
        for info in ({}, {'angle_payload_bits': 32}):
            with self.subTest(info=info), self.assertRaises(OSError):
                self.rx._receive(json.dumps(dict(kind='ready', **info)))
            self.assertFalse(self.rx.connected)
            self.assertTrue(self.rx.events.empty())

    def test_optical_control_commands_cannot_carry_a_pose(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        for command in ('arm', 'home', 'cancel', 'measure', 'finish_angle', 'commit', 'continuous_on', 'continuous_off'):
            self.rx.send(command, 'request-1')
            self.assertEqual(self.rx.commands.get_nowait(), {'cmd': command, 'token': 'request-1'})
        with self.assertRaises(ValueError):
            self.rx.send('move 103 20', 'request-1')
        with self.assertRaises(ValueError):
            self.rx.send('commit 103 20', 'request-1')
        with self.assertRaises(ValueError):
            self.rx.send('finish_angle 103 20', 'request-1')

    def test_continuous_receipt_requires_matching_optical_payload_and_two_writes(self):
        with self.assertRaises(OSError):
            self.rx._receive(json.dumps(dict(kind='ready', angle_payload_bits=14, continuous_active=True)))
        self.rx._receive(json.dumps(dict(kind='ready', angle_payload_bits=14, continuous_active=True, continuous_token='s')))
        event = dict(kind='continuous_applied', token='s', pan=40, tilt=14, rx_monotonic_ns=9000,
                     rx_payload_bits=payload_from_frame(encode_angles(40, 14)),
                     servo_writes=[[1, 2, 0, 40, '', 'continuous_applied'], [2, 3, 1, 14, '', 'continuous_applied']])
        self.rx._receive(json.dumps(event))
        for override in (dict(servo_writes=[]), dict(rx_monotonic_ns=True),
                         dict(rx_payload_bits=payload_from_frame(encode_angles(41, 14)))):
            with self.assertRaises(OSError):
                self.rx._receive(json.dumps(dict(event, **override)))
        with self.assertRaises(OSError):
            self.rx._receive(json.dumps(dict(kind='continuous_started', token='s', bus=3, address=64,
                                             config=8606, sample_ms=1, interval_ms=1, bit_ms=12)))

    def test_decoded_can_report_invalid_compact_angles_but_applied_must_be_in_range(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        event = dict(kind='decoded', token='1', pan=255, tilt=63, rx_payload_bits='1' * 14)
        self.rx._receive(json.dumps(event))
        self.assertEqual(self.rx.events.get_nowait()['rx_payload_bits'], '1' * 14)
        for override in [dict(rx_payload_bits='00'), dict(rx_payload_bits='2' * 14),
                         dict(pan=256), dict(tilt=64), dict(kind='applied')]:
            with self.assertRaises(OSError):
                self.rx._receive(json.dumps(dict(event, **override)))

    def test_xyz_ssh_request_and_reply_require_both_bounded_axes_and_matching_writes(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        self.rx.move_xyz('station-3', 62, 23)
        self.assertEqual(self.rx.commands.get_nowait(), dict(cmd='move_xyz', token='station-3', pan=62, tilt=23))
        for token, pan, tilt in (('', 62, 23), ('x', -1, 23), ('x', 62, True), ('x', 62, 36)):
            with self.assertRaises(ValueError):
                self.rx.move_xyz(token, pan, tilt)
        self.assertTrue(self.rx.commands.empty())
        pan_write = [1, 2, 0, 62, '', 'xyz_applied']
        tilt_write = [2, 3, 1, 23, '', 'xyz_applied']
        ack = dict(kind='xyz_applied', token='station-3', pan=62, tilt=23, servo_writes=[pan_write, tilt_write])
        self.rx._receive(json.dumps(ack))
        self.assertEqual(self.rx.events.get_nowait()['servo_writes'], ack['servo_writes'])
        for bad in (dict(pan=63), dict(tilt=36), dict(servo_writes=[]), dict(servo_writes=[tilt_write, pan_write]),
                    dict(servo_writes=[pan_write, [2, 3, 1, 23, '', 'applied']])):
            with self.subTest(bad=bad), self.assertRaises(OSError):
                self.rx._receive(json.dumps(dict(ack, **bad)))
        self.assertTrue(self.rx.events.empty())

    def test_selected_rate_and_raw_angle_chunks_round_trip_without_pose_fields(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        self.rx.arm_angle('A', 8)
        self.assertEqual(self.rx.commands.get_nowait(), dict(cmd='arm', token='A', bit_ms=8))
        for invalid in (0, 7, True, 2.1):
            with self.assertRaises(ValueError):
                self.rx.arm_angle('A', invalid)
        with self.assertRaises(ValueError):
            self.rx.arm_angle('', 8)
        armed = dict(kind='armed', token='A', sample_ms=1, bit_ms=8, interval_ms=1,
                     bus=3, address=0x40, config=8606)
        batch = dict(kind='angle_samples', token='A', rows=[[0, 5_000_000, 410], [4, 9_000_000, 450]])
        end = dict(kind='angle_samples_end', token='A', count=2)
        for event in (armed, batch, end):
            self.rx._receive(json.dumps(event))
            got = self.rx.events.get_nowait()
            self.assertEqual({key: got[key] for key in event}, event)
            self.assertIn('pc_receive_monotonic_ns', got)
        for event in (dict(armed, sample_ms=2), dict(armed, bit_ms=False), dict(armed, config=0),
                      dict(batch, rows=[]), dict(batch, rows=[[0, 5, 8192]]),
                      dict(batch, rows=[[True, 5, 1]]), dict(batch, rows=[[0, 1]]),
                      dict(end, count=False), dict(end, count=-1)):
            with self.assertRaises(OSError):
                self.rx._receive(json.dumps(event))

    def test_jog_carries_only_bounded_relative_steps_and_checks_reply(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        self.rx.jog('J', 5, -1)
        self.assertEqual(self.rx.commands.get_nowait(), dict(cmd='jog', token='J', pan_step=5, tilt_step=-1))
        for token, pan, tilt in [('J', 103, 20), ('J', 0, 0), ('J', 1, True), ('', 0, 1)]:
            with self.assertRaises(ValueError):
                self.rx.jog(token, pan, tilt)
        self.assertTrue(self.rx.commands.empty())
        reply = dict(kind='jogged', token='J', pan=108, tilt=19,
                     servo_writes=[['1.0', '1.1', 0, 108, '', 'jogged'], ['1.1', '1.2', 1, 19, '', 'jogged']])
        self.rx._receive(json.dumps(reply))
        self.assertEqual(self.rx.events.get_nowait()['servo_writes'], reply['servo_writes'])
        for invalid in (dict(tilt=36), dict(pan=True), dict(token=''),
                        dict(servo_writes=reply['servo_writes'][:1]), dict(pan=107)):
            with self.assertRaises(OSError):
                self.rx._receive(json.dumps(dict(reply, **invalid)))

    def test_same_connection_accepts_matching_raw_sampler_protocol(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        self.rx.send('raw 2', 'run1')
        self.assertEqual(self.rx.commands.get_nowait(), dict(cmd='start', token='run1', interval_ms=2))
        self.rx._receive(b'{"kind":"started","token":"run1","bus":3,"address":64,"config":8606,"interval_ms":2}')
        self.rx._receive(b'{"kind":"sample","token":"run1","seq":3,"rx_monotonic_ns":20,"bus_raw":600}')
        self.rx.send('stop', 'run1')
        self.assertEqual(self.rx.commands.get_nowait(), dict(cmd='stop', token='run1'))
        self.rx._receive(b'{"kind":"stopped","token":"run1"}')
        records = [self.rx.events.get_nowait() for _ in range(3)]
        self.assertEqual([r['kind'] for r in records], ['started', 'sample', 'stopped'])
        self.assertEqual(records[1]['rx_monotonic_ns'], 20)
        self.assertIn('pc_receive_monotonic_ns', records[1])
        for invalid in ('raw 0', 'raw 1001', 'raw 1.2'):
            with self.assertRaises(ValueError):
                self.rx.send(invalid, 'run1')
        with self.assertRaises(OSError):
            self.rx._receive(b'{"kind":"started","token":"run1","bus":1,"address":64,"config":8606,"interval_ms":2}')

    def test_voltage_stream_preserves_rx_time_and_rejects_malformed_rows(self):
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx.events.get_nowait()
        self.rx._receive(b'{"kind":"voltage","token":"t","seq":101,"rx_monotonic_ns":5555,"bus_raw":777}')
        sample = self.rx.events.get_nowait()
        self.assertEqual((sample['seq'], sample['rx_monotonic_ns'], sample['bus_raw']), (101, 5555, 777))
        self.rx._receive(b'{"kind":"measured","token":"t","count":200,"window_start_ns":1,"window_end_ns":1000000001,"max_gap_ns":5000000}')
        self.assertEqual(self.rx.events.get_nowait()['count'], 200)
        with self.assertRaises(OSError):
            self.rx._receive(b'{"kind":"voltage","token":"t","seq":true,"rx_monotonic_ns":1,"bus_raw":777}')
        with self.assertRaises(OSError):
            self.rx._receive(b'{"kind":"measured","token":"t"}')

    def test_failed_arm_still_allows_home_and_unsolicited_ack_fails(self):
        with self.assertRaises(OSError):
            self.rx._receive(b'{"kind":"applied","token":"1","pan":103,"tilt":20}')
        self.rx._receive(b'{"kind":"ready","angle_payload_bits":14}')
        self.rx._receive(b'{"kind":"error","token":"1","message":"INA219 unavailable"}')
        home = dict(kind='home', token='2', pan=103, tilt=20, servo_writes=[
            ['1.0', '1.1', 0, 103, '', 'home'], ['1.1', '1.2', 1, 20, '', 'home']])
        with self.assertRaises(OSError):
            self.rx._receive(json.dumps(dict(home, servo_writes=[])))
        self.rx._receive(json.dumps(home))
        self.assertTrue(self.rx.connected)
        self.assertEqual([self.rx.events.get_nowait()['kind'] for _ in range(3)], ['ready', 'error', 'home'])
        with self.assertRaises(OSError):
            self.rx._receive(b'{"kind":"home","pan":103,"tilt":20}')

    def test_pi_bundle_imports_without_a_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Path(directory) / 'demo.pyz'
            app.write_bytes(receiver_archive())
            script = 'import sys; sys.path.insert(0,sys.argv[1]); from Rx.angle_session import main; assert callable(main)'
            result = subprocess.run([sys.executable, '-I', '-c', script, str(app)], cwd=directory,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(os.path.isdir('/proc/self/fd'), 'Raspberry Pi OS uses Linux procfs')
    def test_anonymous_remote_launcher_leaves_stdin_for_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / 'fixture.pyz'
            with ZipFile(fixture, 'w') as archive:
                archive.writestr('__main__.py', 'print(input(), flush=True)')
            with patch('Tx.Controller.demo_ssh.receiver_archive', return_value=fixture.read_bytes()):
                _, _, *args = shlex.split(self.rx._remote_command())
            result = subprocess.run([sys.executable, *args], cwd=directory, input='home\n', capture_output=True,
                                    text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'home')
