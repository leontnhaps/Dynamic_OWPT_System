"""Operator-triggered pose and voltage comparison at a stationary PV receiver."""
import json
import time
from uuid import uuid4
import tkinter as tk
from tkinter import ttk

from common.angle_demo import FRAME_LEN, HOME_PAN, HOME_TILT, PAN_BITS, encode_angles, payload_from_frame, validate_angles
from common.tx_setup import TX_OPERATING_LIMITS
from common.ook_experiment import SYNC_WORD, THRESHOLD_BITS, TRAILING_ZEROS
from Tx.Controller.angle_demo_panel import AngleDemoPanel
from Tx.Controller.bench_pose import BenchPoseInputs, frame_pose
from Tx.Controller.demo_ssh import verified_servo_writes
from Tx.Controller.final_speed_panel import FinalSpeedPanel
from Tx.Controller.pv_comparison import ComparisonRun
from Tx.Controller.station_tx_controls import StationTxControls


METHODS = {'baseline': '원위치', 'xyz': '실측 XYZ', 'yolo': 'YOLO', 'current': '현재 자세'}
SERVO_SETTLE_S = 1.0
MEASURING = ('pose_settle', 'light_before', 'voltage_window', 'light_after')
SSH_MOVES = ('xyz_ssh', 'yolo_ssh')
VISION = ('vision', 'vision_ssh')
YOLO_SETTINGS = {'tx_pan_plus', 'tx_tilt_plus', 'tx_ref_pan_deg', 'tx_ref_tilt_deg', 'camera_intrinsics_px'}


class PointComparisonPanel(AngleDemoPanel):
    speed = tx_controls = None

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.run = self.station = self.station_view = self.method = None
        self.pose_method = self.pose_source = self.pose_frame = None
        self.pose_ready_at = 0
        self.yolo_results_since = 0
        self.inputs = BenchPoseInputs(self, app)
        self.inputs.pack(fill='x', pady=3)
        self.load_zeros()
        ttk.Button(self.manual_row, text='현재 자세를 Rx (0°, 0°)로 저장',
                   command=self.save_rx_zero).pack(side='left', padx=5)
        ttk.Button(self.readout, text='기본 Rx 영점 복원',
                   command=lambda: self.save_rx_zero(reset=True)).pack(side='left', padx=3)
        self.tx_controls = StationTxControls(self, self)
        self.tx_controls.pack(fill='x')
        actions = ttk.Frame(self)
        actions.pack(anchor='w', pady=(4, 0))
        for label, command in (('실측 XYZ 각도로 이동 · OOK', lambda: self.move_to('xyz')),
                               ('실측 XYZ 각도로 이동 · SSH', lambda: self.move_to('xyz', ssh=True)),
                               ('YOLO 각도로 이동 · OOK', lambda: self.move_to('yolo')),
                               ('YOLO 각도로 이동 · SSH', lambda: self.move_to('yolo', ssh=True))):
            ttk.Button(actions, text=label, command=command).pack(side='left', padx=3)
        ttk.Button(actions, text='현재 전압 10초 측정', command=self.measure).pack(side='left', padx=(9, 2))
        self.active_condition = tk.StringVar(self)
        ttk.Label(actions, textvariable=self.active_condition).pack(side='left', padx=6)
        self.targets = {m: tk.StringVar(self) for m in ('xyz', 'yolo')}
        for m, var in self.targets.items():
            row = ttk.Frame(self)
            row.pack(anchor='w')
            ttk.Label(row, text=f'{METHODS[m]} 목표 Pan / Tilt', width=22).pack(side='left')
            ttk.Label(row, textvariable=var).pack(side='left')
        self.location = tk.StringVar(self)
        ttk.Label(self, textvariable=self.location).pack(anchor='w')
        results = ttk.Frame(self)
        results.pack(anchor='w')
        self.results = {}
        for column, method in enumerate(METHODS):
            var = self.results[method] = tk.StringVar(self)
            ttk.Label(results, textvariable=var).grid(row=0, column=column, padx=(0, 16), sticky='w')
        self.inputs.on_change = self.station_changed
        self.station_changed()
        self.frame_label = tk.StringVar(self)
        self.speed = FinalSpeedPanel(self)
        extra = ttk.Frame(self)
        extra.pack(anchor='w')
        self.extra_button = ttk.Button(extra, text='OOK 속도 시험 · 프레임 보기', command=self.toggle_extra)
        self.extra_button.pack(side='left')
        self.frame_info = ttk.Label(self, textvariable=self.frame_label)
        axis = ttk.Frame(self.diagnostics)
        axis.pack(anchor='w')
        ttk.Label(axis, text='OOK 단일 축 점검 (원위치 기준)').pack(side='left')
        for name in ('Pan', 'Tilt'):
            for offset in (-1, 1):
                ttk.Button(axis, text=f'{name} {offset:+d}°', width=8,
                           command=lambda a=name, d=offset: self.check_axis(a, d)).pack(side='left')
        self.pan.trace_add('write', self.show_frame)
        self.tilt.trace_add('write', self.show_frame)
        self.rate_box.bind('<<ComboboxSelected>>', self.show_frame)
        self.show_frame()

    def pose_label(self, pan, tilt):
        return (f'상대 {pan-self.rx_home[0]:+d}° / {tilt-self.rx_home[1]:+d}°'
                f'  (서보 {pan}° / {tilt}°)')

    def zero_path(self, side):
        return self.app.stage_dir('M6-4') / f'{side}_zero.json'

    def store_zero(self, side, pan, tilt):
        path = self.zero_path(side)
        temp = path.with_suffix('.' + uuid4().hex + '.tmp')
        try:
            temp.write_text(json.dumps(dict(pan=pan, tilt=tilt), allow_nan=False), encoding='utf-8')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def load_zeros(self):
        for side in ('rx','tx'):
            try:
                data = json.loads(self.zero_path(side).read_text(encoding='utf-8'))
                pan, tilt = data['pan'], data['tilt']
                if side == 'rx':
                    validate_angles(pan, tilt)
                    self.rx_home = pan, tilt
                    self.refresh_home()
                else:
                    self.set_tx_reference(pan, tilt)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.status.set(f'{side.upper()} 영점 파일 오류 · 기본값 사용 · {exc}')

    def set_tx_reference(self, pan, tilt, *, save=False):
        for axis, angle in (('pan',pan), ('tilt',tilt)):
            if (type(angle) not in (int, float)
                    or not TX_OPERATING_LIMITS[axis+'_min'] <= angle <= TX_OPERATING_LIMITS[axis+'_max']):
                raise ValueError('Tx 영점이 운용 범위를 벗어났습니다.')
        if save:
            self.store_zero('tx', pan, tilt)
        self.inputs.fields['tx_p0'].set(str(pan))
        self.inputs.fields['tx_t0'].set(str(tilt))

    def save_tx_zero(self, pan, tilt):
        self.set_tx_reference(pan, tilt, save=True)

    def ready_rx_adjustment(self):
        self.ready_tx_motion()
        if self.tx_controls.busy or self.wave is not None or self.continuous_token:
            raise ValueError('현재 동작과 상시 수신을 마친 뒤 Rx 자세를 조절하세요.')

    def save_rx_zero(self, reset=False):
        try:
            self.ready_rx_adjustment()
            if not reset:
                self.ready_rx()
                if self.last_servo_pose is None:
                    raise ValueError('먼저 ‘저장한 Rx 원점으로 이동’을 누른 뒤 방향 버튼으로 수평을 맞추세요.')
            pose = (HOME_PAN, HOME_TILT) if reset else self.last_servo_pose
            validate_angles(*pose)
            self.store_zero('rx', *pose)
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.rx_home = pose
        self.refresh_home()
        self.pan.set('0')
        self.tilt.set('0')
        self.station_changed(force_new=True)
        self.pose_source = self.pose_frame = None
        self.pose_method = 'baseline' if self.last_servo_pose == pose else None
        self.status.set(f'Rx 영점 저장 · 서보 ({pose[0]}°, {pose[1]}°) · 자세 이동 없음')

    def toggle_extra(self):
        if self.speed.winfo_manager():
            self.speed.pack_forget()
            self.frame_info.pack_forget()
        else:
            self.frame_info.pack(anchor='w')
            self.speed.pack(fill='x', pady=3)

    def show_frame(self, *_):
        try:
            bits = encode_angles(self.rx_home[0] + int(self.pan.get()), self.rx_home[1] + int(self.tilt.get()))
        except ValueError:
            self.frame_label.set('각도 프레임 · 범위 안의 정수 각도를 입력하세요.')
            return
        payload = payload_from_frame(bits)
        bit_ms = self.selected_period()
        self.frame_label.set(f'{FRAME_LEN} bit · {1000/bit_ms:g} bit/s ({bit_ms} ms/bit) · '
                             f'레벨 {THRESHOLD_BITS} | 동기 {SYNC_WORD} | Pan {payload[:PAN_BITS]} | '
                             f'Tilt {payload[PAN_BITS:]} | 끝 {TRAILING_ZEROS}')

    @property
    def owns_output(self):
        return (self.method is not None or self.phase == 'speed' or self.optical or bool(self.off_token)
                or bool(self.tx_controls and self.tx_controls.owns_output))

    def allows_pattern(self, request_id):
        if not request_id:
            return False
        if self.phase == 'speed':
            ook = self.app.ook
            return ook.experiment is not None and ook.capture is not None and request_id == ook.trial_id
        return self.optical and self.token == request_id

    def ready_tx_motion(self):
        if self.phase or self.off_token:
            raise ValueError('현재 동작과 응답 확인이 끝나면 조작할 수 있습니다.')

    def ready_action(self, *, optical=False):
        self.ready_tx_motion()
        if self.tx_controls and self.tx_controls.busy:
            raise ValueError('Tx 조작 응답을 기다려 주세요.')
        if not (optical and self.continuous_token):
            self.ready_rx()

    def check_axis(self, axis, offset):
        if self.phase or self.off_token:
            self.status.set('현재 동작이 끝나면 축 방향을 확인할 수 있습니다.')
            return
        self.pan.set(str(offset if axis == 'Pan' else 0))
        self.tilt.set(str(offset if axis == 'Tilt' else 0))
        self.transmit()

    def station_changed(self, force_new=False):
        if self.method is not None or self.phase in SSH_MOVES:
            self.stop('지점 또는 보정 설정이 변경되어 이번 동작을 중지했습니다.')
        try:
            station = self.inputs.snapshot()
        except ValueError as exc:
            # A partially typed entry must not discard earlier measurements.
            # All actions that can capture data validate the completed snapshot.
            self.targets['xyz'].set(str(exc))
            self.location.set('지점과 좌표를 확인하세요.')
            return
        if self.station is not None and not force_new:
            changed = {key for key in station.keys() | self.station.keys()
                       if station.get(key) != self.station.get(key)}
            if changed <= YOLO_SETTINGS:
                if changed:
                    self.targets['yolo'].set('변경한 보정값으로 다시 계산하세요.')
                    if self.pose_method == 'yolo':
                        self.pose_method = self.pose_source = self.pose_frame = None
                    self.yolo_results_since = len(self.run.results)
                    self.station = station
                    try:
                        self.run.log_station(dict(event='yolo_settings_updated', settings=station))
                    except OSError as exc:
                        self.status.set(f'보정값 기록 오류 · {exc}')
                self.preview_xyz(station)
                self.show_results()
                return
        self.run = self.station = self.station_view = None
        self.pose_method = self.pose_source = self.pose_frame = None
        self.yolo_results_since = 0
        self.targets['yolo'].set('현재 지점 영상으로 계산 전')
        self.preview_xyz(station)
        self.location.set(f'지점 {station["point_id"]} · 현재 자세에서 전압을 측정할 수 있습니다.')
        self.show_results()

    def preview_xyz(self, station):
        try:
            pan, tilt, _ = self.inputs.estimate_xyz(station)
            self.targets['xyz'].set(self.pose_label(pan, tilt))
        except ValueError as exc:
            self.targets['xyz'].set(str(exc))

    def tx_moved(self):
        # Tx motion changes the optical conditions, but does not move the Rx servos.
        if self.method is not None or self.phase in SSH_MOVES:
            self.stop('동작 중에 Tx 조준이 변경됐습니다.')
        self.run = self.station = self.station_view = None
        self.yolo_results_since = 0
        self.location.set('Tx 조준 변경 · 다음 측정부터 새 조준 조건으로 기록합니다.')
        self.show_results()

    def ensure_station(self):
        snapshot = self.inputs.snapshot()
        view = self.current_view()
        if self.run is not None:
            if snapshot != self.station:
                self.station_changed(force_new=True)
            elif view != self.station_view:
                self.tx_moved()
        if self.run is None:
            self.run = ComparisonRun(self.app.stage_dir('M6-4'), snapshot)
            self.station, self.station_view = snapshot, view
            self.show_results()
        return view

    def current_view(self):
        session, command_id, pan, tilt = frame_pose(self.app.current)
        if self.tx_controls:
            self.tx_controls.check_frame(self.app.current)
        return dict(session=session, pan=pan, tilt=tilt, command_id=command_id)

    def check_station(self):
        if self.inputs.snapshot() != self.station or self.current_view() != self.station_view:
            raise ValueError('측정 중 Tx 조준, 연결 또는 지점이 바뀌었습니다.')

    def show_results(self):
        completed = {}
        if self.run:
            for index, row in enumerate(self.run.results):
                if row.get('success') and (row['method'] != 'yolo' or index >= self.yolo_results_since):
                    completed[row['method'], row['laser_on']] = row['mean_v']
            comparisons = sum(method != 'current' for method, level in completed)
            self.location.set(f'지점 {self.station["point_id"]} · {comparisons}/6개 비교 조건 측정 · '
                              f'{self.run.folder.parent.name}/{self.run.folder.name}')
        for key, var in self.results.items():
            levels = []
            for state in (False, True):
                v = completed.get((key, state))
                levels.append('—' if v is None else f'{v:.3f} V')
            var.set(f'{METHODS[key]}  OFF {levels[0]}  |  ON {levels[1]}')

    def home(self):
        # Independent SSH operation, including when Tx is disconnected.
        try:
            self.ready_rx_adjustment()
            self.ready_rx()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.pose_method = self.pose_source = self.pose_frame = None
        super().home()

    def start_servo_check(self, steps):
        try:
            self.ready_rx_adjustment()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        super().start_servo_check(steps)

    def move_xyz_ssh(self):
        try:
            if self.phase:
                raise ValueError('진행 중인 동작이 끝나면 Rx를 이동할 수 있습니다.')
            self.ready_rx()
            if self.wave is not None:
                raise ValueError('이전 송신의 Rx 파형을 저장하고 있습니다.')
            station = self.inputs.snapshot()
            pan, tilt, estimate = self.inputs.estimate_xyz(station)
        except ValueError as exc:
            self.status.set(str(exc))
            return

        self.apply_ssh('xyz', pan, tilt, estimate, station)

    def apply_ssh(self, method, pan, tilt, estimate, station):
        frame = self.pose_frame if method == 'yolo' else None
        self.begin(method + '_ssh')
        self.clear_servo_pose(f'{METHODS[method]} · SSH 쓰기 응답 대기')
        self.pose_frame = frame
        self.targets[method].set(self.pose_label(pan, tilt))
        self.pose_source = dict(method=method, transport='ssh', ssh_token=self.token,
                                pan=pan, tilt=tilt, estimate=estimate, pose_settings=station)
        if method == 'yolo':
            self.pose_source['tx_view'] = self.station_view
        else:
            # An XYZ calculation also works with no Tx camera. Keep its aim when available.
            try:
                self.pose_source['tx_view'] = self.current_view()
            except ValueError:
                self.pose_source['tx_view'] = None
        try:
            self.log_ssh_move('requested')
            # The existing XYZ SSH command accepts absolute angles from either estimator.
            self.rx.move_xyz(self.token, pan, tilt)
            self.status.set(f'{METHODS[method]} · SSH · {self.pose_label(pan, tilt)} · 두 축 쓰기 응답 대기')
        except (OSError, ValueError) as exc:
            self.stop(str(exc))

    def log_ssh_move(self, outcome, **details):
        event = dict(event=f'{self.phase}_{outcome}', token=self.token, **self.pose_source, **details)
        self.record(event)
        if self.run is not None and self.station == self.pose_source['pose_settings']:
            self.run.log_station(event)

    def move_to(self, method, *, ssh=False):
        if ssh and method == 'xyz':
            return self.move_xyz_ssh()
        started = False
        try:
            self.ready_action(optical=not ssh)
            if self.wave is not None:
                raise ValueError('이전 송신의 Rx 파형을 저장하고 있습니다.')
            if not ssh:
                if self.tx_controls.light_level():
                    raise ValueError('Laser OFF를 누른 뒤 계산각을 OOK로 전송하세요.')
                self.app.ook.check_ready()
            self.ensure_station()
            self.method = method
            started = True
            self.pose_method = self.pose_source = self.pose_frame = None
            if method == 'xyz':
                self.send_estimate(self.inputs.estimate_xyz(self.station))
            else:
                self.begin('vision_ssh' if ssh else 'vision')
                self.deadline = time.monotonic() + 120
                self.pose_frame = self.app.current[0]
                self.inputs.start_yolo(self.station, self.app.current)
                self.status.set(f'현재 영상에서 PV 검출 중 · 계산 후 Rx에 {"SSH" if ssh else "OOK"} 전송')
        except (ValueError, OSError) as exc:
            if started:
                self.stop(str(exc))
            else:
                self.status.set(str(exc))

    def send_estimate(self, result):
        pan, tilt, meta = result
        self.check_station()
        if self.phase == 'vision_ssh':
            self.ready_rx()
            self.apply_ssh('yolo', pan, tilt, meta, self.station)
            return
        self.targets[self.method].set(self.pose_label(pan, tilt))
        self.pose_source = dict(method=self.method, transport='ook', estimate=meta, tx_view=self.station_view,
                                pose_settings=self.station)
        self.run.log_station(dict(event='estimate', **self.pose_source, pan=pan, tilt=tilt))
        self.pan.set(str(pan-self.rx_home[0]))
        self.tilt.set(str(tilt-self.rx_home[1]))
        self.phase = None
        super().transmit()
        if self.phase not in ('off', 'continuous_tx_off'):
            raise ValueError(self.status.get())
        self.run.log_station(dict(event='optical_angle_command', token=self.token, method=self.method,
                                  pan=pan, tilt=tilt, bit_ms=self.bit_ms, tx_only=self.optical_only,
                                  waveform_folder=str(self.wave.folder) if self.wave else None))

    def waveform_context(self):
        context = super().waveform_context()
        if self.method in ('xyz', 'yolo'):
            context.update(method=self.method, station=self.station, point_id=self.station['point_id'],
                           station_folder=str(self.run.folder))
        return context

    def transmit(self, *, tx_only=False):
        if self.phase or self.off_token:
            self.status.set('현재 동작이 끝나면 전송할 수 있습니다.')
            return
        if self.tx_controls and (self.tx_controls.busy or self.tx_controls.owns_output):
            self.status.set('Laser OFF 및 Tx 응답 확인 후 전송하세요.')
            return
        self.pose_method = self.pose_source = self.pose_frame = None
        super().transmit(tx_only=tx_only)

    def applied_pose(self, pan, tilt):
        super().applied_pose(pan, tilt)
        self.pose_method = 'baseline' if self.phase == 'home' else None
        self.pose_ready_at = time.monotonic() + SERVO_SETTLE_S

    def clear_servo_pose(self, reason):
        super().clear_servo_pose(reason)
        self.pose_method = self.pose_source = self.pose_frame = None

    def record_verification(self, event):
        super().record_verification(event)
        if self.run is not None and self.method in ('xyz', 'yolo'):
            self.run.log_station(dict(event, method=self.method))

    def finish_if_confirmed(self):
        method, token = self.method, self.token
        super().finish_if_confirmed()
        if method in ('xyz', 'yolo') and self.phase is None and self.tx_done and self.rx_done:
            self.pose_method, self.method = method, None
            self.pose_source['ook_token'] = token
            self.tx_controls.probe_light(token + '-pose-ready')
            self.status.set(f'{METHODS[method]} · {self.pose_label(*self.last_servo_pose)} 적용 확인 · '
                            '현재 전압 10초 측정을 누르세요.')

    def measure(self):
        started = False
        try:
            self.ready_action()
            view = self.ensure_station()
            level = self.tx_controls.light_level()
            pan, tilt = self.last_servo_pose or (None, None)
            method = self.pose_method if self.last_servo_pose and self.pose_method else 'current'
            source = self.pose_source if method in ('xyz', 'yolo') else None
            estimate_view = source.get('tx_view') if source else None
            self.run.start(method, dict(tx_at_start=view, rx_pan_deg=pan, rx_tilt_deg=tilt,
                           rx_command_confirmed=self.last_servo_pose is not None,
                           tx_reaimed_since_estimate=view != estimate_view if estimate_view is not None else None,
                           pose_source=source, home=list(self.rx_home),
                           servo_settle_s=SERVO_SETTLE_S), laser_on=bool(level))
            self.method = method
            self.begin('pose_settle')
            started = True
            self.measure_level = level
            if self.pose_frame is not None and self.method == 'yolo':
                self.run.save_frame(self.pose_frame)
            self.status.set('Rx 자세 정착 후 현재 조명 상태에서 10초간 측정합니다.')
            self.tick_measure()
        except (OSError, ValueError) as exc:
            if started:
                self.stop(str(exc))
            else:
                self.status.set(str(exc))

    def tick_measure(self):
        if self.phase == 'pose_settle' and time.monotonic() >= self.pose_ready_at:
            self.phase = 'light_before'
            self.deadline = time.monotonic() + 5
            self.tx_controls.probe_light(self.token + '-before')
        elif self.phase == 'voltage_window':
            elapsed = min(10, max(0, time.monotonic() - self.window_request - .5))
            line = (f'{METHODS[self.method]} · Laser {"ON" if self.measure_level else "OFF"} · '
                    f'전압 측정 {elapsed:.1f} / 10초')
            if self.status.get() != line:
                self.status.set(line)

    def receive_light(self, event):
        before = self.phase == 'light_before'
        expected = self.token + ('-before' if before else '-after')
        if event.get('request_id') != expected:
            return
        if event.get('event') == 'error':
            raise ValueError('Tx 조명 상태 조회 실패 · ' + event.get('message', ''))
        state = self.tx_controls.confirmed_light(event, expected)
        self.run.log(event)
        if before:
            if state[0] != self.measure_level:
                raise ValueError('측정 버튼을 누른 뒤 레이저 상태가 변경됐습니다.')
            self.light_at_start = state
            self.phase = 'voltage_window'
            self.window_request = time.monotonic()
            self.deadline = self.window_request + 18
            self.rx.send('measure', self.token)
        elif state != self.light_at_start:
            raise ValueError('10초 수집 중 Tx GPIO 상태가 변경되어 이 측정을 실패로 기록했습니다.')
        else:
            self.check_station()
            row = self.run.finish(True, '')
            self.phase = self.token = self.method = None
            self.show_results()
            if row['success']:
                self.status.set(f'{METHODS[row["method"]]} · Laser {"ON" if row["laser_on"] else "OFF"} · '
                                f'10초 평균 {row["mean_v"]:.3f} V · 표준편차 {row["sd_v"]:.3f} V · '
                                f'{row["n"]}개 표본 저장')
            else:
                self.status.set(row['reason'])

    def on_rx(self, event):
        if str(event.get('token')).startswith('grid-v-'):
            self.app.grid_panel.on_rx(event)
            return
        kind = event['kind']
        if (self.phase in SSH_MOVES and event.get('token') == self.token
                and kind in ('error', 'timeout', 'cancelled')):
            self.stop(event.get('message') or 'Rx SSH 서보 쓰기를 확인하지 못했습니다.')
            return
        if kind == 'xyz_applied' and self.phase in SSH_MOVES:
            if event.get('token') != self.token:
                return
            if time.monotonic() > self.deadline:
                self.stop('응답 시간 초과')
                return
            source = self.pose_source
            method = source['method']
            goal = source['pan'], source['tilt']
            try:
                if method == 'yolo':
                    self.check_station()
                writes = verified_servo_writes(event, 'xyz_applied')
                if writes != goal or (event.get('pan'), event.get('tilt')) != goal:
                    raise ValueError(f'{METHODS[method]} 목표각과 Rx SSH 서보 쓰기 응답이 다릅니다.')
                source['servo_writes'] = event['servo_writes']
                self.log_ssh_move('applied')
            except (ValueError, OSError) as exc:
                self.stop(str(exc))
                return
            self.applied_pose(*goal)
            self.pose_method = method
            self.phase = self.token = self.method = None
            self.status.set(f'{METHODS[method]} · SSH · {self.pose_label(*goal)} 두 축 쓰기 확인 · '
                            '현재 전압 10초 측정을 누르세요.')
            return
        if kind in ('started', 'sample', 'stopped'):
            return
        if kind in ('voltage', 'measured'):
            if self.phase == 'voltage_window' and event.get('token') == self.token:
                if kind == 'voltage':
                    self.run.sample(event)
                else:
                    self.run.measured(event)
                    self.phase = 'light_after'
                    self.deadline = time.monotonic() + 5
                    self.tx_controls.probe_light(self.token + '-after')
            return
        super().on_rx(event)

    def event(self, event):
        if self.tx_controls:
            self.tx_controls.event(event)
        if (self.off_token and event.get('request_id') == self.off_token
                and event.get('event') == 'laser' and event.get('laser_gpio_level') == 0):
            self.app.ook.output_requested = False
        try:
            if self.method is not None:
                kind = event.get('event')
                if (kind in ('outputs_off', 'hello', 'ready', 'agent')
                        or (kind == 'network' and event.get('port') == 7600 and event.get('state') != 'connected')):
                    raise ValueError('Tx 세션 또는 출력 상태가 변경되어 동작을 중지했습니다.')
                if kind == 'servo' and event.get('operation') in ('move', 'servo_config'):
                    raise ValueError('Tx 자세 또는 서보 설정이 변경되어 동작을 중지했습니다.')
                if self.phase in MEASURING:
                    if kind in ('laser', 'laser_pattern', 'ir_cut', 'move'):
                        raise ValueError('측정 중 Tx 자세 또는 광출력 명령이 변경됐습니다.')
                    if self.phase in ('light_before', 'light_after'):
                        self.receive_light(event)
                    return
            was_optical_only = self.optical_only
            super().event(event)
            if was_optical_only and self.phase is None:
                self.method = None
        except (ValueError, OSError) as exc:
            self.stop(str(exc))

    def stop(self, reason):
        if self.phase == 'speed':
            self.speed.stop()
            return
        was_measuring = self.phase in MEASURING
        if self.phase in SSH_MOVES:
            label = METHODS[self.pose_source['method']]
            if reason.startswith('응답 시간 초과'):
                reason = f'{label} · Rx SSH 서보 쓰기 응답 시간 초과'
            try:
                self.log_ssh_move('unconfirmed', reason=reason)
            except OSError as exc:
                reason = f'{reason} · 기록 오류 {exc}'
            self.clear_servo_pose(f'{label} · SSH 적용 미확인')
            self.phase = self.token = self.method = None
            self.status.set(reason)
            return
        if reason.startswith('응답 시간 초과'):
            if self.phase in ('light_before', 'light_after'):
                reason = 'Tx 조명 상태 조회 응답 시간 초과'
            elif self.phase == 'voltage_window':
                reason = 'Rx의 10초 전압 수집 완료 응답 시간 초과'
            elif self.phase in VISION:
                reason = '현재 지점의 YOLO 검출 응답 시간 초과'
        if self.phase in VISION:
            self.inputs.cancel_yolo()
        if self.phase == 'voltage_window' and self.rx and self.rx.connected:
            try:
                self.rx.send('cancel', self.token)
            except OSError:
                pass
        try:
            super().stop(reason)
        finally:
            self.method = None
            if was_measuring and self.run and self.run.trial_folder:
                try:
                    self.run.finish(False, reason)
                except (OSError, ValueError) as exc:
                    self.status.set(f'{reason} · 기록 오류 {exc}')

    def tick(self):
        if self.tx_controls and self.selected:
            self.tx_controls.tick()
            if hasattr(self, 'active_condition'):
                method = METHODS.get(self.pose_method, '현재 자세')
                if self.last_servo_pose is None:
                    method += ' (Rx 명령각 미확인)'
                if self.pose_method and self.pose_source and self.pose_source.get('transport'):
                    method += ' (' + self.pose_source['transport'].upper() + ')'
                light = {0: 'OFF', 1: 'ON'}.get(self.tx_controls.light, '미확인')
                text = f'현재 조건 · {method} / Laser {light}'
                if self.active_condition.get() != text:
                    self.active_condition.set(text)
        if self.speed:
            self.speed.tick()
            if self.speed.running:
                return
        super().tick()
        if self.selected and self.method is not None:
            try:
                self.check_station()
                if self.phase in VISION:
                    result = self.inputs.poll_yolo()
                    if result is not None:
                        self.send_estimate(result)
                elif self.phase in MEASURING:
                    self.tick_measure()
            except (ValueError, OSError) as exc:
                self.stop(str(exc))

    def leave(self):
        if self.speed and self.speed.running:
            self.speed.stop()
            pending = self.app.ook.pending
            self.speed.release()
            if pending:
                self.off_token = pending[0]
                self.off_status.set('속도 측정 중지 · Tx OFF 확인 대기')
            else:
                self.off_token = 'm6-speed-' + self.speed.last_root.name + '-stop'
                self.stop('속도 측정 중지 · Tx OFF 재확인')
        super().leave()
        if self.tx_controls:
            self.tx_controls.leave()

    def close(self):
        try:
            self.leave()
        finally:
            self.release_wave(closing=True)
            self.wave_review.close()
            self.inputs.close()
