"""One stationary Rx position. All waits yield to the controller's normal polling loop."""
import io
import os
import re
import time
from uuid import uuid4

from PIL import Image

from common.servo import move_from
from common.trajectory_grid import PointWriter, read_point_peak
from common.tx_setup import TX_CAMERA_SETTINGS, TX_OPERATING_LIMITS
from Tx.Controller.bench_pose import CAMERA
from Tx.Controller.grid_view import GridView
from Tx.Controller.grid_voltage import GridVoltage


class GridPanel(GridView):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.task = self.writer = self.voltage = self.token = None
        self.demo = app.angle_demo

    def dataset(self):
        name = self.fields['dataset'].get().strip()
        if not re.fullmatch(r'[\w-]{1,40}', name):
            raise ValueError('데이터셋 이름은 한글·영문·숫자·밑줄·하이픈으로 입력하세요 (최대 40자).')
        return self.app.stage_dir('M6-4') / ('trajectory_' + name)

    def open_folder(self):
        try:
            folder = self.dataset()
            os.startfile(folder if folder.is_dir() else folder.parent)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))

    def show_peak(self, point, peak, state):
        self.peak_text.set(f'지점 {point} · {state} · 측정 구역 내 최대 ON 평균 {peak.on_v:.3f} V'
                           f' · Tx Pan {peak.pan_deg}° / Tilt {peak.tilt_deg}°'
                           f' · ON−OFF {peak.net_v:+.3f} V')

    def show_saved_peak(self):
        try:
            point = int(self.fields['point'].get())
            peak = read_point_peak(self.dataset(), point)
            self.show_peak(point, peak, '수집 완료')
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.peak_text.set('')
            self.status.set(str(exc))

    def next_point(self):
        try:
            spec = self.grid_spec()
            if spec.point == spec.point_count:
                raise ValueError('마지막 지점입니다.')
            self.fields['point'].set(str(spec.point + 1))
            self.live.set('')
            self.progress['value'] = 0
            self.status.set('Rx를 다음 위치에 놓고 새 Tx 범위를 확인하세요.')
        except ValueError as exc:
            self.status.set(str(exc))

    def connect_rx(self):
        if self.demo.rx and self.demo.rx.port != self.demo.target.get().strip():
            self.demo.leave()
            self.demo.selected = True
        self.demo.connect()
        self.status.set(self.demo.rx_status.get() if self.demo.rx else self.demo.status.get())

    def prepare(self):
        self.demo.retry_preview()
        self.status.set('카메라·GPIO 준비 요청 · 미리보기와 연결 상태를 확인하세요.')

    def blocks(self, command):
        if not self.task or (self.token and command.get('request_id') == self.token):
            return False
        action = command.get('cmd')
        return action in ('move','servo_config','preview','snap','ir_cut','laser_pattern') or (
            action == 'laser' and command.get('value') != 0)

    def start_scan(self):
        self.begin()

    def manual_move(self, pan, tilt):
        self.begin((pan, tilt))

    def begin(self, corner=None):
        if self.task:
            return
        try:
            self.demo.ready_tx_motion()
            ook = self.app.ook
            if (self.demo.owns_output or ook.busy or ook.pending or self.app.servo.pending
                    or self.app.stationary.active or self.app.stationary.preparing
                    or self.app.timing.active or self.app.timing.preparing or self.app.timing.profile.running):
                raise ValueError('진행 중인 Tx 동작을 끝내거나 준비 응답을 기다리세요.')
            if self.demo.tx_controls.light_level() != 0:
                raise ValueError('중지 · 레이저 OFF를 먼저 누르세요.')
            self.demo.tx_controls.check_frame(self.app.current)
            meta = self.app.current[1]
            self.session = meta['session']
            self.ir_level = meta.get('ir_gpio_level')
            if self.app.size != (CAMERA.width, CAMERA.height):
                raise ValueError('Tx·카메라 준비를 눌러 기본 해상도를 적용하세요.')
            spec = self.grid_spec()
            if corner is None:
                self.demo.ready_rx()
                if self.demo.rx.port != self.demo.target.get().strip():
                    raise ValueError('변경한 Rx 주소로 SSH 연결을 먼저 누르세요.')
                self.settle, self.off_s, self.on_s = (
                    float(self.fields[k].get()) for k in ('settle_s','off_s','on_s'))
                if not (0 <= self.settle <= 60 and 0.1 <= self.off_s <= 10 and 0.1 <= self.on_s <= 10):
                    raise ValueError('안정화는 0~60초, ON·OFF 측정은 각각 0.1~10초입니다.')
                self.writer = PointWriter(self.dataset(), spec, dict(
                    settle_s=self.settle, off_s=self.off_s, on_s=self.on_s,
                    rx_target=self.demo.rx.port, rx_last_command=self.demo.last_servo_pose,
                    tx_session=self.session, speed=100, acc=1, camera=meta.get('requested'),
                    laser_reference_px=[CAMERA.laser_u, CAMERA.laser_v],
                    ir_gpio_level=self.ir_level, started_unix_ns=time.time_ns()))
                self.progress.configure(maximum=spec.cell_count, value=0)
                self.live.set('')
                self.peak_text.set(f'지점 {spec.point} · 첫 ON 전압 측정 대기')
            self.lock(True)
            self.task = self.collect(spec, corner)
            self.tick()
        except (ValueError, OSError, KeyError) as exc:
            self.status.set(str(exc))

    def request(self, action, **params):
        self.token = 'grid-' + uuid4().hex
        self.reply = None
        command = dict(cmd=action, request_id=self.token, **params)
        if action == 'laser':
            if not self.app.send(command):
                raise OSError('레이저 명령 전송 실패')
        else:
            self.app.servo.request(command)
            if not self.app.servo.pending:
                raise OSError('서보 명령 전송 실패')
        deadline = time.monotonic() + 5
        while self.reply is None:
            if time.monotonic() > deadline:
                raise ValueError(action + ' 명령 응답 시간 초과')
            yield
        reply = self.reply
        self.token = None
        if action == 'laser':
            if reply['event'] != 'laser' or reply.get('laser_gpio_level') != params['value']:
                raise ValueError('레이저 GPIO 응답 불일치')
            self.revision = reply['gpio_revision']
        elif (reply['event'] != 'servo' or reply.get('operation') != action
              or reply.get('simulated') is not False or not reply.get('available')):
            raise ValueError('실제 Tx 서보 응답을 확인할 수 없습니다.')
        return reply

    def move(self, pan, tilt, limits):
        target = move_from(dict(pan=pan, tilt=tilt, speed=100, acc=1), limits)
        event = yield from self.request('move', **target)
        self.pose = dict(target, command_id=event['request_id'])
        if event.get('state') != 'serial_written' or event.get('commanded') != self.pose:
            raise ValueError('전송된 Tx 명령각 불일치')

    def settle_wait(self):
        due = time.monotonic() + self.settle
        while time.monotonic() < due:
            yield

    def capture(self, on, *, measure_voltage=True):
        seconds = (self.on_s if on else self.off_s) if measure_voltage else 0
        self.result = None
        began = time.monotonic()
        self.voltage = GridVoltage(self.demo.rx, seconds) if measure_voltage else None
        photo = None
        while photo is None or (measure_voltage and self.result is None):
            if time.monotonic() > began + seconds + 5:
                raise ValueError('해당 명령각의 새 영상 또는 전압 응답 시간 초과' if measure_voltage
                                 else '해당 명령각의 새 OFF 영상 수신 시간 초과')
            jpeg, meta, received, wall = self.app.current
            if received > began and meta.get('gpio_revision') == self.revision:
                pose = (meta.get('servo_at_capture_start') or {}).get('commanded')
                if pose == self.pose and meta.get('laser_gpio_level') == int(on):
                    photo = (jpeg, dict(meta, gui_receive_unix_ns=wall))
            yield
        self.voltage = None
        return photo, self.result

    @staticmethod
    def check_photo(jpeg):
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.size != (CAMERA.width, CAMERA.height) or image.format != 'JPEG':
                raise ValueError('촬영 영상의 해상도 또는 형식이 바뀌었습니다.')
            image.load()

    def collect(self, spec, corner):
        self.status.set('레이저 OFF 및 Tx 서보 운용 범위 확인 중…')
        yield from self.request('laser', value=0)
        info = yield from self.request('servo_status')
        if info.get('limits') is None:
            info = yield from self.request('servo_config', **TX_OPERATING_LIMITS)
        limits = info['limits']
        for axis in ('pan','tilt'):
            if (getattr(spec, axis+'_min') < limits[axis+'_min']
                    or getattr(spec, axis+'_max') > limits[axis+'_max']):
                raise ValueError(f'{axis} 범위가 현재 Tx 운용 범위를 벗어납니다.')
        self.demo.tx_moved()
        if corner is not None:
            yield from self.move(*corner, limits)
            self.status.set(f'Tx 명령각 {corner}° · 미리보기에서 수신부 위치를 확인하세요.')
            return

        writer = self.writer
        off_photos = spec.voltage_mode == 'center_quarter'
        for i, (pan, tilt) in enumerate(spec.poses()):
            label = f'지점 {spec.point} · {i+1}/{spec.cell_count} · Tx ({pan}°, {tilt}°)'
            self.status.set(label + ' · OFF 이동 및 안정화')
            yield from self.move(pan, tilt, limits)
            yield from self.settle_wait()
            if i == 0:
                self.status.set(label + ' · OFF 기준 전압 측정 중')
                off_photo, baseline = yield from self.capture(False)
                writer.baseline(*baseline)
                self.live.set(f'OFF {writer.off_v:.3f} V')
            elif off_photos:
                self.status.set(label + ' · 레이저 OFF 사진 수신 중')
                off_photo, _ = yield from self.capture(False, measure_voltage=False)
            if spec.measures_voltage(pan, tilt):
                self.status.set(label + ' · ON 전압 측정 중')
                yield from self.request('laser', value=1)
                yield from self.settle_wait()
                on_photo, (stats, samples) = yield from self.capture(True)
                yield from self.request('laser', value=0)
                jpeg, meta = off_photo if off_photos else on_photo
                self.check_photo(jpeg)
                net = writer.add(pan, tilt, jpeg, meta, stats, samples)
                self.show_peak(spec.point, writer.peak, f'{writer.measured}/{spec.voltage_cell_count}개 측정')
                self.live.set(f"OFF {writer.off_v:.3f} V   ON {stats['mean_v']:.3f} V   차이 {net:+.3f} V")
            else:
                jpeg, meta = off_photo
                self.check_photo(jpeg)
                writer.add_photo(pan, tilt, jpeg, meta)
                self.live.set(f'Tx ({pan}°, {tilt}°) · OFF 사진 저장 · 전압 미측정')
            self.progress['value'] = i+1
        writer.finish()
        self.writer = None
        self.show_peak(spec.point, writer.peak, '수집 완료')
        self.status.set(f'사진 {writer.saved}장 · ON 전압 {writer.measured}개 저장 완료 · 레이저 OFF 응답 확인 · {writer.path}')

    def event(self, event):
        if not self.task:
            return
        kind = event.get('event')
        if self.token and event.get('request_id') == self.token:
            if kind == 'error':
                self.abort(event.get('message') or 'Tx 요청 실패')
            else:
                self.reply = event
        elif (kind in ('hello','agent','ready','outputs_off','laser','laser_pattern','ir_cut')
              or (kind == 'network' and event.get('state') != 'connected')
              or (kind == 'servo' and event.get('operation') in ('move','servo_config'))):
            self.abort('Tx 연결 또는 제어 상태 변경')

    def on_rx(self, event):
        if self.voltage:
            try:
                result = self.voltage.accept(event)
                if result is not None:
                    self.result = result
            except (KeyError, ValueError, OSError) as exc:
                self.abort(str(exc))

    def tick(self):
        if not self.task:
            return
        try:
            frame = self.app.current
            if (not frame or time.monotonic()-frame[2] > 2 or frame[1].get('session') != self.session
                    or frame[1].get('simulated') is not False or frame[1].get('ir_gpio_level') != self.ir_level):
                raise ValueError('Tx 영상 중단 또는 카메라 상태 변경')
            if self.writer:
                self.demo.ready_rx()
            next(self.task)
        except StopIteration:
            self.task = None
            self.lock(False)
        except Exception as exc:
            # A capture or storage failure must never leave the laser enabled.
            self.abort(str(exc) or type(exc).__name__)

    def abort(self, reason):
        self.task = self.token = None
        self.demo.tx_controls.off()
        if self.voltage:
            try:
                self.voltage.cancel()
            except (OSError, ValueError) as exc:
                reason += f' · Rx 중지 오류 {exc}'
            self.voltage = None
        if self.writer:
            if self.writer.peak is not None:
                self.show_peak(self.writer.spec.point, self.writer.peak, f'중단 전 {self.writer.measured}개 측정')
            else:
                self.peak_text.set(f'지점 {self.writer.spec.point} · 저장된 ON 전압 없음')
            try:
                self.writer.finish(reason)
            except OSError as exc:
                reason += f' · 저장 오류 {exc}'
            self.writer = None
        self.lock(False)
        self.status.set('중지 · ' + reason)

    def stop_scan(self):
        self.abort('사용자 중지 · 레이저 OFF 요청')

    def leave(self):
        if self.task:
            self.abort('수집 탭 종료')
