"""Run the grid state machine with device replies and temporary on-disk captures."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from common.angle_demo import VOLTAGE_SAMPLE_MS
from common.trajectory_grid import lookup_next
from common.tx_setup import TX_CAMERA_SETTINGS, TX_OPERATING_LIMITS
from tests.test_ook_panel import Value
from Tx.Controller.grid_panel import GridPanel


class GridPanelFixture(unittest.TestCase):
    voltage_mode = 'full'
    pan_max = 1
    tilt_max = 0

    def setUp(self):
        # On Windows the real monotonic clock may give adjacent simulated frames the same timestamp.
        self.now = 100.
        clock = patch('Tx.Controller.grid_panel.time', wraps=time)
        clock.start().monotonic.side_effect = lambda: self.now
        self.addCleanup(clock.stop)
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        p = self.panel = GridPanel.__new__(GridPanel)
        p.task = p.token = p.writer = p.voltage = None
        p.demo = Mock(owns_output=False, rx=Mock(port='rx'), target=Value('rx'), last_servo_pose=(103, 20))
        p.demo.tx_controls.light_level.return_value = 0
        p.fields = {k: Value(str(v)) for k, v in dict(
            point=1, step_deg=5, period_s=.72, pan_min=0, pan_max=self.pan_max,
            tilt_min=0, tilt_max=self.tilt_max,
            voltage_mode=self.voltage_mode,
            dataset='test', settle_s=0, off_s=.1, on_s=.1).items()}
        p.live, p.status, p.peak_text = Value(), Value(), Value()
        p.lock = Mock()
        p.progress = Mock(__setitem__=Mock())
        self.commands = []
        self.revision = 0
        self.level = None

        def send(command):
            self.commands.append(command)
            if command['cmd'] in ('servo_status', 'move'):
                p.app.servo.pending = command
            return True

        size = TX_CAMERA_SETTINGS['width'], TX_CAMERA_SETTINGS['height']
        jpg = io.BytesIO()
        Image.new('RGB', size).save(jpg, 'JPEG')
        self.jpeg = jpg.getvalue()
        off_jpg = io.BytesIO()
        Image.new('RGB', size, 'blue').save(off_jpg, 'JPEG')
        self.off_jpeg = off_jpg.getvalue()
        p.app = SimpleNamespace(servo=SimpleNamespace(pending=None, request=send),
                                stationary=Mock(active=False, preparing=False),
                                timing=Mock(active=False, preparing=False, profile=Mock(running=False)),
                                ook=Mock(busy=False, pending=None), size=size, send=send,
                                stage_dir=lambda stage: Path(work.name) / stage)
        self.frame(None)
        p.start_scan()
        self.reply('laser', 0)
        self.reply('servo_status')
        self.reply('move')

    def frame(self, pose, age=0, **overrides):
        meta = dict(session='test', simulated=False, requested=TX_CAMERA_SETTINGS,
                    laser_gpio_level=self.level, gpio_revision=self.revision, ir_gpio_level=0,
                    servo_at_capture_start=dict(commanded=pose))
        meta.update(overrides)
        self.now += .01
        self.panel.app.current = self.jpeg if self.level else self.off_jpeg, meta, self.now-age, time.time_ns()

    def reply(self, action, level=None):
        p = self.panel
        self.assertEqual(len(self.commands), 1, p.status.get())
        cmd = self.commands.pop()
        self.assertEqual(cmd['cmd'], action)
        token = cmd['request_id']
        if action == 'laser':
            self.assertEqual(cmd['value'], level)
            self.revision += 1
            self.level = level
            event = dict(event='laser', laser_gpio_level=level, gpio_revision=self.revision)
        else:
            event = dict(event='servo', operation=action, simulated=False,
                         available=True, limits=TX_OPERATING_LIMITS)
            if action == 'move':
                self.assertEqual(self.level, 0, 'Laser OFF must be acknowledged before moving')
                self.pose = {k: cmd[k] for k in ('pan', 'tilt', 'speed', 'acc')}
                self.pose['command_id'] = token
                event.update(state='serial_written', commanded=self.pose)
            p.app.servo.pending = None
        p.event(dict(event, request_id=token))
        p.tick()

    def measure(self, raw):
        p = self.panel
        token = p.voltage.token
        p.on_rx(dict(kind='started', token=token, interval_ms=VOLTAGE_SAMPLE_MS))
        for seq in range(100 // VOLTAGE_SAMPLE_MS + 1):
            p.on_rx(dict(kind='sample', token=token, seq=seq, bus_raw=raw,
                         rx_monotonic_ns=seq*VOLTAGE_SAMPLE_MS*1_000_000))
        p.on_rx(dict(kind='stopped', token=token))
        for pose, age in [(dict(self.pose, command_id='previous'), 0), (self.pose, 1)]:
            self.frame(pose, age)
            p.tick()
            p.tick()
            self.assertFalse(self.commands, 'Stale frame advanced the scan')
        self.frame(self.pose)
        p.tick()
        p.tick()


class GridPanelFlow(GridPanelFixture):
    def test_two_cells_share_one_baseline_and_wait_for_fresh_images(self):
        p = self.panel
        self.measure(250)
        self.reply('laser', 1)
        self.measure(500)
        self.assertIn('첫 ON 전압 측정 대기', p.peak_text.get())
        self.reply('laser', 0)
        self.assertIn('1/2개 측정 · 측정 구역 내 최대 ON 평균 2.000 V · Tx Pan 0° / Tilt 0° · ON−OFF +1.000 V',
                      p.peak_text.get())
        self.reply('move')
        self.reply('laser', 1)
        self.measure(750)
        self.reply('laser', 0)
        self.assertIsNone(p.task)
        completed = '지점 1 · 수집 완료 · 측정 구역 내 최대 ON 평균 3.000 V · Tx Pan 1° / Tilt 0° · ON−OFF +2.000 V'
        self.assertEqual(p.peak_text.get(), completed)
        p.peak_text.set('')
        p.show_saved_peak()
        self.assertEqual(p.peak_text.get(), completed)
        for pan, gain in ((0, 1), (1, 2)):
            cell = lookup_next(p.dataset(), 72, pan, 0)
            self.assertEqual(cell['status'], 'ok', p.status.get())
            self.assertEqual(cell['net_v'], gain)
            self.assertEqual(Path(cell['image']).read_bytes(), self.jpeg)

    def test_stop_during_on_measurement_ignores_late_events(self):
        p = self.panel
        self.measure(250)
        self.reply('laser', 1)
        token = p.voltage.token
        p.stop_scan()
        p.demo.tx_controls.off.assert_called_once()
        p.demo.rx.send.assert_called_with('stop', token)
        p.on_rx(dict(kind='started', token=token, interval_ms=VOLTAGE_SAMPLE_MS))
        p.tick()
        self.assertIsNone(p.task)
        self.assertFalse(self.commands)
        self.assertIn('저장된 ON 전압 없음', p.peak_text.get())
        self.assertEqual(lookup_next(p.dataset(), 72, 0, 0)['status'], 'incomplete_point')

    def test_aborted_scan_keeps_peak_among_saved_cells_only(self):
        p = self.panel
        self.measure(250)
        self.reply('laser', 1)
        self.measure(500)
        self.reply('laser', 0)
        p.stop_scan()
        self.assertIn('중단 전 1개 측정 · 측정 구역 내 최대 ON 평균 2.000 V · Tx Pan 0° / Tilt 0°', p.peak_text.get())
        p.show_saved_peak()
        self.assertEqual(p.peak_text.get(), '')
        self.assertIn('완료된 수집 기록이 없습니다', p.status.get())


class ShiftedTiltGridFlow(GridPanelFixture):
    voltage_mode = 'center_third'
    pan_max = 0
    tilt_max = 8

    def test_displayed_and_recorded_voltage_rows_match_shifted_tilt(self):
        p = self.panel
        p.plan, p.coverage = Value(), Value()
        p._show_plan()
        self.assertIn('Tilt 1~3°', p.coverage.get())
        self.measure(250)
        for tilt in range(1, 9):
            self.reply('move')
            self.assertEqual(self.pose['tilt'], tilt)
            self.frame(self.pose)
            p.tick()
            p.tick()
            if 1 <= tilt <= 3:
                self.reply('laser', 1)
                self.measure(500)
                self.reply('laser', 0)
        self.assertIsNone(p.task, p.status.get())
        point = p.dataset() / 'point_0001'
        manifest = json.loads((point / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['spec']['voltage_tilt_offset_deg'], -2)
        self.assertEqual(manifest['voltage_cell_count'], 3)
        for tilt in range(9):
            observed = lookup_next(p.dataset(), 72, 0, tilt)
            self.assertEqual(observed['status'], 'ok' if 1 <= tilt <= 3 else 'photo_only')
            self.assertEqual(Path(observed['image']).read_bytes(), self.off_jpeg)


class CentralVoltageGridFlow(GridPanelFixture):
    voltage_mode = 'center_third'
    pan_max = 4

    def capture_off(self):
        p = self.panel
        self.assertIsNone(p.voltage)
        self.assertEqual(self.level, 0)
        for pose, age, overrides in (
                (dict(self.pose, command_id='previous'), 0, {}),
                (self.pose, 1, {}),
                (self.pose, 0, {'laser_gpio_level': 1}),
                (self.pose, 0, {'gpio_revision': self.revision - 1})):
            self.frame(pose, age, **overrides)
            p.tick()
            p.tick()
            self.assertFalse(self.commands, 'Wrong or stale OFF frame advanced the scan')
        self.frame(self.pose)
        p.tick()
        p.tick()

    def test_all_five_photos_are_off_and_only_central_third_is_measured(self):
        p = self.panel
        self.measure(250)  # First pose supplies the shared baseline and its OFF photograph.
        for pan in range(1, 5):
            self.reply('move')
            self.assertEqual(self.pose['pan'], pan)
            self.capture_off()
            if pan in (1, 2):
                self.reply('laser', 1)
                self.measure(500 if pan == 1 else 750)
                self.reply('laser', 0)
                self.assertIn(f'{pan}/2개 측정', p.peak_text.get())
        self.assertIsNone(p.task, p.status.get())
        self.assertFalse(self.commands)
        self.assertEqual(self.revision, 5, 'One initial OFF and two central ON/OFF pairs expected')
        calls = [c.args[0] for c in p.demo.rx.send.call_args_list]
        self.assertEqual(calls.count(f'raw {VOLTAGE_SAMPLE_MS}'), 3)
        self.assertIn('사진 5장 · ON 전압 2개', p.status.get())
        self.assertIn('최대 ON 평균 3.000 V · Tx Pan 2° / Tilt 0°', p.peak_text.get())
        for pan in range(5):
            cell = lookup_next(p.dataset(), 72, pan, 0)
            self.assertEqual(cell['status'], 'ok' if pan in (1, 2) else 'photo_only')
            self.assertEqual(Path(cell['image']).read_bytes(), self.off_jpeg)
            self.assertEqual(cell['frame']['laser_gpio_level'], 0)
            self.assertEqual(cell['net_v'], {1: 1, 2: 2}.get(pan))

    def test_stop_waiting_for_off_image_preserves_incomplete_point(self):
        p = self.panel
        self.measure(250)
        self.reply('move')
        self.assertIsNone(p.voltage)
        folder = p.writer.path
        p.stop_scan()
        self.frame(self.pose)
        p.tick()
        self.assertFalse(self.commands)
        self.assertEqual(self.level, 0)
        self.assertEqual(self.revision, 1)
        self.assertIsNone(p.task)
        self.assertEqual(json.loads((folder/'aborted.json').read_text(encoding='utf-8'))['saved'], 1)
        self.assertEqual(lookup_next(p.dataset(), 72, 0, 0)['status'], 'incomplete_point')
