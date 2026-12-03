"""Single optical pose command from the PC to the stationary Rx demonstration rig."""
import json
import math
import queue
import time
import tkinter as tk
import uuid
from datetime import datetime
from tkinter import ttk

from common.angle_demo import (ANGLE_BIT_PERIODS, BIT_MS, DECODE_SAMPLE_MS, HOME_PAN, HOME_TILT,
                               MAX_PAN, MAX_TILT, RX_VIEWPOINT, decode_angles, encode_angles, payload_from_frame)
from common.ook_experiment import TRAILING_ZEROS
from Rx.ina219_ook_stream import SAMPLE_CONFIG
from Tx.Controller.angle_waveform import AngleWaveform, WaveformReview
from Tx.Controller.demo_ssh import DemoSsh, optical_servo_writes, verified_servo_writes
from Tx.Controller.pi_ook_rx import DEFAULT_RX_TARGET


CHECK_DWELL_S = 1.0
RATE_LABELS = {ms: f'{1000/ms:.2f}'.rstrip('0').rstrip('.') + f' bit/s  ({ms} ms/bit)'
               for ms in ANGLE_BIT_PERIODS}


class AngleDemoPanel(ttk.Frame):
    rx_home = (HOME_PAN, HOME_TILT)
    wave = wave_review = draining_rx = None
    continuous_token = continuous_receipt = None

    def __init__(self, parent, app):
        super().__init__(parent, padding=8)
        self.app = app
        self.rx = self.token = self.phase = self.logpath = self.off_token = None
        self.selected = self.prepared = False
        self.target = tk.StringVar(value=DEFAULT_RX_TARGET)
        self.password = tk.StringVar()
        self.pan = tk.StringVar(value='0')
        self.tilt = tk.StringVar(value='0')
        self.rx_status = tk.StringVar(value='Rx 미연결')
        self.off_status = tk.StringVar()
        self.status = tk.StringVar(value='원위치 기준으로 각도를 입력하세요.')
        self.applied = tk.StringVar(self)
        self.verification = tk.StringVar(self)
        self.listener_status = tk.StringVar(value='상시 수신 상태 미확인')
        self.clear_servo_pose('Rx 미연결')
        row = ttk.Frame(self)
        row.pack(anchor='w', pady=4)
        for label, variable, width, mask in [('Rx SSH', self.target, 24, ''),
                                             ('비밀번호 (키 인증은 빈칸)', self.password, 14, '*')]:
            ttk.Label(row, text=label).pack(side='left', padx=3)
            ttk.Entry(row, textvariable=variable, width=width, show=mask).pack(side='left')
        ttk.Button(row, text='SSH 연결', command=self.connect).pack(side='left', padx=5)
        ttk.Label(row, textvariable=self.rx_status).pack(side='left', padx=4)
        self.diagnostic_toggle = ttk.Button(row, text='서보·OOK 점검 열기', command=self.toggle_diagnostics)
        self.diagnostic_toggle.pack(side='left', padx=4)
        manual = ttk.LabelFrame(self, text=f'Rx 수동 조절 (SSH) · {RX_VIEWPOINT}', padding=3)
        manual.pack(anchor='w')
        self.manual_row = controls = ttk.Frame(manual)
        controls.pack(anchor='w')
        ttk.Button(controls, text='저장한 Rx 원점으로 이동', command=self.home).pack(side='left', padx=2)
        self.jog_size = tk.IntVar(self, value=1)
        for step in (1, 5):
            ttk.Radiobutton(controls, text=f'{step}°', variable=self.jog_size, value=step).pack(side='left')
        for label, dp, dt in (('← 왼쪽 (Pan +)', 1, 0), ('→ 오른쪽 (Pan −)', -1, 0),
                              ('↑ 위 (Tilt −)', 0, -1), ('↓ 아래 (Tilt +)', 0, 1)):
            ttk.Button(controls, text=label,
                       command=lambda p=dp, t=dt: self.jog(p, t)).pack(side='left', padx=2)
        self.readout = readout = ttk.Frame(manual)
        readout.pack(anchor='w')
        ttk.Label(readout, text='Rx 마지막 확인 명령각').pack(side='left', padx=3)
        ttk.Label(readout, textvariable=self.applied, font='TkHeadingFont').pack(side='left', padx=6)
        listener = ttk.Frame(self)
        listener.pack(anchor='w')
        ttk.Button(listener, text='상시 수신 켜기', command=lambda: self.set_listening(True)).pack(side='left', padx=3)
        ttk.Button(listener, text='상시 수신 끄기', command=lambda: self.set_listening(False)).pack(side='left')
        ttk.Label(listener, textvariable=self.listener_status).pack(side='left', padx=6)
        rates = ttk.Frame(self)
        rates.pack(anchor='w', fill='x')
        ttk.Label(rates, text='각도 OOK 속도').pack(side='left', padx=3)
        self.rate_box = ttk.Combobox(rates, width=26, values=tuple(RATE_LABELS.values()), state='readonly')
        self.rate_box.set(RATE_LABELS[BIT_MS])
        self.rate_box.pack(side='left', padx=3)
        self.wave_review = WaveformReview(rates)
        self.wave_review.pack(side='left', padx=4)
        self.diagnostic_slot = ttk.Frame(self)
        self.diagnostic_slot.pack(fill='x')
        self.diagnostics = ttk.Frame(self.diagnostic_slot)
        check_box = ttk.LabelFrame(self.diagnostics, text=f'Rx 서보 점검 (SSH) · {RX_VIEWPOINT}', padding=4)
        check_box.pack(anchor='w', pady=3)
        check = ttk.Frame(check_box)
        check.pack(anchor='w')
        ttk.Button(check, text='두 축 한 번에 확인', command=self.check_both).pack(side='left', padx=3)
        ttk.Button(check, text='점검 중지', command=self.stop_servo_check).pack(side='left', padx=3)
        row = ttk.Frame(self)
        row.pack(anchor='w', pady=4)
        self.relative_inputs = []
        for name, variable, maximum in [('Pan', self.pan, MAX_PAN), ('Tilt', self.tilt, MAX_TILT)]:
            label = ttk.Label(row)
            label.pack(side='left', padx=4)
            box = ttk.Spinbox(row, increment=1, width=6, textvariable=variable)
            box.pack(side='left')
            self.relative_inputs.append((name, maximum, label, box))
        ttk.Button(row, text='전송 (OOK)', command=self.transmit).pack(side='left', padx=6)
        ttk.Button(row, text='광송신만 (8 ms)', command=lambda: self.transmit(tx_only=True)).pack(side='left')
        ttk.Button(row, text='송신 중지', command=lambda: self.stop('사용자 중지')).pack(side='left', padx=3)
        ttk.Button(row, text='Tx 카메라 다시 준비', command=self.retry_preview).pack(side='left', padx=3)
        self.home_text = tk.StringVar(self)
        ttk.Label(readout, textvariable=self.home_text).pack(side='left', padx=3)
        self.refresh_home()
        ttk.Label(self, textvariable=self.status).pack(anchor='w')
        ttk.Label(self, textvariable=self.verification).pack(anchor='w')
        ttk.Label(self, textvariable=self.off_status).pack(anchor='w')

    def refresh_home(self):
        for zero, (axis, maximum, label, box) in zip(self.rx_home, self.relative_inputs):
            label.configure(text=f'상대 {axis} ({-zero}° ~ +{maximum-zero}°)')
            box.configure(from_=-zero, to=maximum-zero)
        self.home_text.set(f'Rx 영점 ({self.rx_home[0]}°, {self.rx_home[1]}°)')
        if self.last_servo_pose is not None:
            self.display_pose(*self.last_servo_pose)

    def toggle_diagnostics(self):
        if self.diagnostics.winfo_manager():
            self.diagnostics.pack_forget()
            self.diagnostic_toggle.configure(text='서보·OOK 점검 열기')
        else:
            self.diagnostics.pack(anchor='w')
            self.diagnostic_toggle.configure(text='서보·OOK 점검 닫기')

    @property
    def optical(self):
        return self.phase in ('off', 'arming', 'optical', 'continuous_tx_off', 'continuous_tx')

    @property
    def optical_only(self):
        return self.phase in ('continuous_tx_off', 'continuous_tx')

    def set_listening(self, enabled):
        if self.phase or self.off_token or self.wave is not None:
            self.status.set('현재 동작이 끝나면 상시 수신 모드를 변경하세요.')
            return
        if self.rx is None or not self.rx.connected:
            self.status.set('상시 수신을 켜거나 끄려면 Rx SSH를 먼저 연결하세요.')
            return
        if enabled == bool(self.continuous_token):
            self.status.set('Rx가 이미 상시 수신 중입니다.' if enabled else '상시 수신이 이미 꺼져 있습니다.')
            return
        self.begin('continuous_start' if enabled else 'continuous_stop')
        if not enabled:
            self.token = self.continuous_token
        try:
            self.rx.send('continuous_on' if enabled else 'continuous_off', self.token)
            self.status.set('Rx 상시 수신 모드 응답 대기…')
        except (OSError, ValueError) as exc:
            self.stop(str(exc))

    def listener_state(self, token):
        if token != self.continuous_token:
            self.continuous_receipt = None
        self.continuous_token = token
        if token:
            self.rate_box.set(RATE_LABELS[BIT_MS])
            self.rate_box.state(['disabled'])
            self.rate_box.event_generate('<<ComboboxSelected>>')
            self.listener_status.set('상시 수신 중 · 125 bit/s · 광명령 대기')
        else:
            self.rate_box.state(['!disabled'])
            self.listener_status.set('상시 수신 꺼짐')

    def record(self, event):
        try:
            if self.logpath is None:
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                self.logpath = self.app.stage_dir('M6-4') / f'angle_demo_{stamp}.jsonl'
            with self.logpath.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(event, pc_unix_ns=time.time_ns()), ensure_ascii=False) + '\n')
        except OSError as exc:
            self.rx_status.set(f'시연 기록 저장 오류 · {exc}')

    def connect(self):
        if self.draining_rx is not None:
            self.status.set('이전 Rx 파형을 저장한 뒤 다시 연결하세요.')
            return
        if self.rx is not None:
            self.status.set('Rx SSH 연결 상태를 확인하세요.')
            return
        old = self.app.ook
        if old.busy:
            self.status.set('진행 중인 OOK 시험을 먼저 종료하세요.')
            return
        try:
            if old.arduino is not None:
                old.disconnect_rx()  # The final tab takes ownership of the selected Rx.
            self.rx = DemoSsh(self.target.get(), self.password.get())
            self.password.set('')
            self.rx_status.set('Rx SSH 연결 중…')
        except (ValueError, OSError) as exc:
            self.rx_status.set(str(exc))

    def retry_preview(self):
        if not self.optical:
            self.prepared = False
            self.status.set('Tx 연결 및 카메라 준비 중…')

    def ready_rx(self):
        if self.continuous_token:
            raise ValueError('이 Rx 작업을 하려면 상시 수신 끄기를 먼저 누르세요.')
        if self.rx is None or not self.rx.connected:
            raise ValueError('먼저 Rx SSH를 연결하세요.')

    def begin(self, phase):
        self.token = 'm6-demo-' + uuid.uuid4().hex
        self.phase = phase
        self.deadline = time.monotonic() + 5

    def check_both(self):
        pan, tilt = self.rx_home
        self.start_servo_check((None, (5 if pan+5 <= MAX_PAN else -5, 0), None,
                                (0, 5 if tilt+5 <= MAX_TILT else -5), None))

    def jog(self, pan, tilt):
        step = self.jog_size.get()
        self.start_servo_check(((pan * step, tilt * step),))

    def start_servo_check(self, steps):
        if self.phase or self.off_token:
            self.status.set('현재 동작과 OFF 확인이 끝난 뒤 서보를 점검하세요.')
            return
        try:
            self.ready_rx()
            if steps[0] is not None and self.last_servo_pose is None:
                raise ValueError('현재 Rx 명령각이 없습니다. 먼저 ‘저장한 Rx 원점으로 이동’을 누르세요.')
            self.check_steps = list(steps)
            self.next_check_step()
        except (ValueError, OSError) as exc:
            self.stop(str(exc))

    def next_check_step(self):
        delta = self.check_steps.pop(0)
        if delta is None:
            self.check_goal = self.rx_home
            self.begin('check_home')
            self.request_home()
        else:
            pan, tilt = self.last_servo_pose
            self.check_goal = (pan + delta[0], tilt + delta[1])
            if not (0 <= self.check_goal[0] <= MAX_PAN and 0 <= self.check_goal[1] <= MAX_TILT):
                raise ValueError(f'점검 범위는 Pan 0~{MAX_PAN}°, Tilt 0~{MAX_TILT}°입니다.')
            self.begin('check_jog')
            self.rx.jog(self.token, *delta)
        self.record(dict(event='servo_check_requested', token=self.token, pan=self.check_goal[0],
                         tilt=self.check_goal[1], rx_viewpoint=RX_VIEWPOINT))
        self.status.set(f'SSH 점검 · Pan {self.check_goal[0]}°, Tilt {self.check_goal[1]}° 응답 대기')

    def stop_servo_check(self):
        if self.phase in ('check_home', 'check_jog', 'check_pause'):
            self.stop('서보 점검 중지 · 다음 동작을 취소했습니다.')

    def selected_period(self):
        if self.continuous_token:
            return BIT_MS
        index = self.rate_box.current()
        if index < 0:
            raise ValueError('목록에서 실험한 각도 OOK 속도를 선택하세요.')
        return ANGLE_BIT_PERIODS[index]

    def waveform_context(self):
        return dict(method='manual', rx_ssh_target=self.target.get().strip(),
                    pan=self.goal[0], tilt=self.goal[1])

    def transmit(self, *, tx_only=False):
        if self.phase:
            return
        tx_only = tx_only or bool(self.continuous_token)
        try:
            if not tx_only:
                self.ready_rx()
            if self.wave is not None:
                raise ValueError('이전 송신의 Rx 파형을 저장하고 있습니다.')
            if self.off_token:
                raise ValueError('이전 송신 OFF 미확인 · 송신 중지를 눌러 OFF를 다시 확인하세요.')
            try:
                pan, tilt = self.rx_home[0] + int(self.pan.get()), self.rx_home[1] + int(self.tilt.get())
            except ValueError as exc:
                raise ValueError('Pan과 Tilt는 1° 단위 정수로 입력하세요.') from exc
            if not (0 <= pan <= MAX_PAN and 0 <= tilt <= MAX_TILT):
                raise ValueError('입력칸 옆에 표시된 Pan·Tilt 범위 안에서 선택하세요.')
            self.bits = encode_angles(pan, tilt)
            self.app.ook.check_ready()
            hw = self.app.ook.hardware
            if hw.get('simulated') is not False or 'laser_pattern' not in hw.get('capabilities', []):
                raise ValueError('광신호 전송에는 실제 Tx 연결이 필요합니다.')
            self.goal = (pan, tilt)
            self.tx_payload = payload_from_frame(self.bits)
            if tx_only:
                self.begin('continuous_tx_off')
                self.bit_ms = BIT_MS
                self.record(dict(event='optical_only_requested', token=self.token, tx_frame_bits=self.bits,
                                 bit_ms=BIT_MS, pan=pan, tilt=tilt))
                self.status.set('광송신만 · Tx OFF 확인 중…')
                if not self.app.send(dict(cmd='laser', value=0, request_id=self.token)):
                    self.stop('Tx OFF 요청 실패')
                return
            self.frame_check = self.decoded_payload = self.decoded_pose = self.write_pose = self.servo_rows = None
            self.tx_done = self.rx_done = self.commit_sent = False
            self.bit_ms = self.selected_period()
            self.show_verification()
            self.off_status.set('')
            self.begin('off')
            self.arm_sent = False
            self.wave_outcome = None
            try:
                self.wave = AngleWaveform(self.app.stage_dir('M6-4'), self.token, self.bit_ms, self.bits,
                                          context=self.waveform_context())
            except (ValueError, OSError):
                self.phase = self.token = None
                raise
            self.rate_box.state(['disabled'])
            self.wave_review.recording(self.wave.folder)
            requested = dict(event='requested', token=self.token, pan=pan, tilt=tilt, bit_ms=self.bit_ms,
                             tx_frame_bits=self.bits, tx_payload_bits=self.tx_payload,
                             waveform_folder=str(self.wave.folder))
            self.record(requested)
            self.wave.tx_event(requested)
            self.status.set('Tx OFF 확인 중…')
            if not self.app.send(dict(cmd='laser', value=0, request_id=self.token)):
                self.stop('Tx OFF 요청 실패')
        except (ValueError, OSError) as exc:
            if self.optical:
                self.stop(str(exc))
            else:
                self.status.set(str(exc))

    def request_home(self):
        if self.rx_home == (HOME_PAN, HOME_TILT):
            self.rx.send('home', self.token)
        else:
            self.rx.move_xyz(self.token, *self.rx_home)

    def home(self):
        if self.phase == 'home':
            return
        try:
            self.ready_rx()
            if self.optical:
                self.stop('원위치 요청으로 광송신 중지')
            self.begin('home')
            self.request_home()
            self.record(dict(event='home_requested', token=self.token, home=self.rx_home))
            self.status.set('SSH로 Rx 원위치 명령 확인 중…')
        except (ValueError, OSError) as exc:
            self.stop(str(exc))

    def stop(self, reason):
        optical, tx_only, old_token = self.optical, self.optical_only, self.token
        if (self.phase in ('check_home', 'check_jog', 'home', 'bench_home')
                or (self.phase == 'optical' and self.commit_sent)):
            self.clear_servo_pose('마지막 명령 미확인 · 원위치 (SSH)로 다시 확인하세요.')
        self.phase = self.token = None  # Late ACKs must not dispatch a frame.
        if optical:
            if not tx_only and self.rx is not None and self.rx.connected:
                try:
                    self.rx.send('cancel', old_token)
                except OSError:
                    pass
            self.off_token = old_token + '-stop'
        if self.off_token:
            self.off_status.set('Tx OFF 미확인 · 송신 중지 버튼으로 다시 요청할 수 있습니다.')
            self.app.send(dict(cmd='laser', value=0, request_id=self.off_token))
        if old_token:
            self.record(dict(event='stopped', token=old_token, reason=reason))
        self.status.set(reason)
        if optical and not tx_only:
            self.log_verification(old_token, False, reason)

    def show_verification(self):
        def pose_text(pose):
            return '—' if pose is None else f'{pose[0]}° / {pose[1]}°'
        detail = ''
        observed = self.frame_check.get('payload_bits') if self.frame_check else None
        if observed is not None:
            matches = sum(tx == rx for tx, rx in zip(self.tx_payload, observed))
            detail = f' · payload {matches}/{len(self.tx_payload)}비트 일치'
            if self.decoded_pose is None:
                detail += f' (관측값 {pose_text(decode_angles(observed))})'
        if self.frame_check and self.frame_check.get('tail_bits') is not None:
            detail += f" · 끝 4비트 {self.frame_check['tail_bits']}"
        self.verification.set(f'최근 OOK (Pan / Tilt)    Tx 요청 {pose_text(self.goal)}    '
                              f'Rx 광복호 {pose_text(self.decoded_pose)}    '
                              f'Rx 서보 쓰기 {pose_text(self.write_pose)}{detail}')

    def record_verification(self, event):
        self.record(event)

    def log_verification(self, token, success, reason):
        report = dict(event='angle_verification', token=token, success=success, reason=reason,
                      bit_ms=self.bit_ms, tx_completed=self.tx_done, tx_payload_bits=self.tx_payload,
                      tx_angles=self.goal, rx_payload_bits=self.decoded_payload,
                      rx_angles=self.decoded_pose, frame_check=self.frame_check, commit_sent=self.commit_sent,
                      servo_angles=self.write_pose, servo_writes=self.servo_rows)
        if self.wave is not None and token == self.wave.token:
            report['waveform_folder'] = str(self.wave.folder)
            self.wave_outcome = (success, reason)
            self.drain_until = time.monotonic() + 3
            try:
                self.wave.tx_event(report)
            except (ValueError, OSError) as exc:
                self.rx_status.set(f'Rx 파형 결과 기록 오류 · {exc}')
            if not self.arm_sent or self.wave.end_received:
                self.finish_wave()
        self.record_verification(report)

    def finish_wave(self):
        wave, self.wave = self.wave, None
        self.rate_box.state(['!disabled'])
        try:
            wave.finish(*self.wave_outcome)
            self.wave_review.analyze(wave.folder)
        except (ValueError, OSError) as exc:
            self.rx_status.set(f'Rx 파형 저장 오류 · {exc}')

    def wave_packet(self, event):
        if self.wave is None or self.wave.token != event.get('token'):
            return
        if event['kind'] == 'angle_samples':
            self.wave.samples(event)
        else:
            self.wave.end_samples(event)
            if self.wave_outcome is not None:
                self.finish_wave()

    def applied_pose(self, pan, tilt):
        self.last_servo_pose = (pan, tilt)
        self.display_pose(pan, tilt)

    def display_pose(self, pan, tilt):
        self.applied.set(f'Pan {pan}°    Tilt {tilt}°     (원위치 대비 Pan {pan-self.rx_home[0]:+d}°, '
                         f'Tilt {tilt-self.rx_home[1]:+d}°)')

    def clear_servo_pose(self, reason):
        self.last_servo_pose = None
        self.applied.set(f'Pan —    Tilt —     ({reason})')

    def on_rx(self, event):
        kind = event['kind']
        if kind in ('angle_samples', 'angle_samples_end'):
            self.wave_packet(event)
            return
        self.record(event)
        if kind == 'armed' and self.wave is not None and self.wave.token == event.get('token'):
            try:
                self.wave.tx_event(event)
            except (ValueError, OSError) as exc:
                if self.optical:
                    self.stop(str(exc))
                else:
                    self.rx_status.set(str(exc))
                return
        if kind == 'ready':
            self.rx_status.set('Rx SSH 연결됨')
            self.clear_servo_pose('‘저장한 Rx 원점으로 이동’을 누른 뒤 방향 버튼으로 수평을 맞추세요.')
            self.verification.set('')
            if 'continuous_active' in event:
                self.listener_state(event.get('continuous_token') if event['continuous_active'] else None)
            return
        if kind in ('continuous_started', 'continuous_stopped'):
            token = event['token']
            if kind == 'continuous_stopped' and token != self.continuous_token:
                return
            if self.phase in ('continuous_start', 'continuous_stop') and self.token == token:
                self.phase = self.token = None
            self.listener_state(token if kind == 'continuous_started' else None)
            if kind == 'continuous_started':
                self.clear_servo_pose('새 광명령 수신 대기')
                self.verification.set('')
            self.status.set('Rx가 레이저 명령을 기다립니다.' if self.continuous_token else 'Rx 상시 수신을 껐습니다.')
            return
        if kind == 'continuous_applied':
            if event['token'] != self.continuous_token:
                return
            stamp = event['rx_monotonic_ns']
            if self.continuous_receipt is not None and stamp < self.continuous_receipt:
                return
            self.continuous_receipt = stamp
            self.applied_pose(event['pan'], event['tilt'])
            self.listener_status.set(f'상시 수신 중 · 마지막 광복호·서보 쓰기  '
                                     f'Pan {event["pan"]}°  Tilt {event["tilt"]}°')
            return
        if kind == 'error' and self.continuous_token and event.get('token') == self.continuous_token:
            if event.get('continuous_active') is False:
                self.listener_state(None)
                self.clear_servo_pose('상시 수신 오류')
            if self.phase == 'continuous_stop':
                self.phase = self.token = None
            self.status.set('Rx 상시 수신 · ' + event.get('message', '오류'))
            return
        if kind == 'error' and not event.get('token'):
            self.stop('Rx 오류 · ' + event.get('message', ''))
            return
        if not self.token or event.get('token') != self.token:
            return
        if (self.phase in ('home', 'check_home', 'check_jog') and kind in ('home', 'jogged', 'xyz_applied')
                and time.monotonic() > self.deadline):
            self.stop('Rx 수동 이동 응답 시간 초과 · 원점으로 이동해서 다시 확인하세요.')
            return
        if self.phase in ('home','check_home') and self.rx_home != (HOME_PAN, HOME_TILT):
            if kind == 'xyz_applied':
                if (time.monotonic() > self.deadline or
                        verified_servo_writes(event, 'xyz_applied') != self.rx_home):
                    self.stop('Rx 영점 서보 쓰기 응답 불일치 또는 시간 초과')
                    return
                kind = 'home'
            elif kind == 'home':
                self.stop('저장한 Rx 영점과 다른 원위치 응답')
                return
        if kind == 'timeout' and self.optical:
            self.stop(self.verification_timeout())
        elif kind in ('error', 'timeout', 'cancelled'):
            if (kind == 'error' and self.phase == 'optical' and self.tx_done and self.wave.end_received
                    and event.get('frame_check') is not None):
                self.frame_check = event['frame_check']
                self.show_verification()
            self.stop(event.get('message') or '유효한 광명령 수신을 확인하지 못했습니다.')
        elif kind in ('decoded', 'applied') and self.optical and self.phase != 'optical':
            if kind == 'applied':
                self.clear_servo_pose('승인과 대응하지 않는 Rx 서보 응답')
            self.stop('광프레임 송신 요청 전에 Rx 응답이 도착했습니다.')
        elif ((self.phase == 'check_home' and kind == 'home') or
              (self.phase == 'check_jog' and kind == 'jogged')):
            if (event.get('pan'), event.get('tilt')) != self.check_goal:
                self.stop('점검 요청과 Rx가 응답한 서보 각도가 다릅니다.')
                return
            self.applied_pose(*self.check_goal)
            self.token = None
            if self.check_steps:
                self.phase = 'check_pause'
                self.check_due = time.monotonic() + CHECK_DWELL_S
            else:
                self.phase = None
                self.status.set('Rx SSH 이동 완료 · 두 축의 명령각을 확인했습니다.')
        elif kind == 'home' and self.phase == 'home':
            if (event.get('pan'), event.get('tilt')) != self.rx_home:
                self.stop('Rx 원위치 응답 각도 불일치')
                return
            self.applied_pose(*self.rx_home)
            self.pan.set('0')
            self.tilt.set('0')
            self.phase = self.token = None
            self.status.set('원위치 · Rx 서보 명령 적용 확인 (SSH)')
        elif kind == 'armed' and self.phase == 'arming':
            if event.get('capture_mode') != 'post_tx':
                self.stop('Rx가 전압 기록 후 복호 모드를 확인하지 않았습니다. Rx SSH를 다시 연결하세요.')
                return
            if (event.get('bit_ms'), event.get('sample_ms'), event.get('interval_ms'),
                    event.get('bus'), event.get('address'), event.get('config')) != (
                    self.bit_ms, DECODE_SAMPLE_MS, DECODE_SAMPLE_MS, 3, 0x40, SAMPLE_CONFIG):
                self.stop('Rx가 확인한 각도 OOK 속도 또는 INA219 설정이 요청과 다릅니다.')
                return
            self.start_pattern('optical')
        elif kind == 'decoded' and self.phase == 'optical':
            if not self.tx_done:
                self.stop('Tx 송신 완료와 Rx 전압 기록 종료 요청 전에 복호 응답이 도착했습니다.')
                return
            if not self.wave.end_received:
                self.stop('Rx 각도 파형 종료 응답 전에 복호 결과가 도착했습니다.')
                return
            check = event.get('frame_check')
            if (not isinstance(check, dict) or check.get('verified') is not True
                    or check.get('header_verified') is not True or check.get('tail_bits') != TRAILING_ZEROS
                    or check.get('payload_bits') != event['rx_payload_bits']):
                self.stop('Rx가 헤더·payload·끝 4비트를 모두 확인한 복호 응답이 필요합니다.')
                return
            self.frame_check = check
            self.decoded_payload = event['rx_payload_bits']
            self.decoded_pose = (event['pan'], event['tilt'])
            self.show_verification()
            if self.decoded_payload != self.tx_payload or self.decoded_pose != self.goal:
                self.stop('Tx 요청과 Rx 광복호 payload 또는 각도가 다릅니다.')
            elif not self.commit_sent:
                self.rx.send('commit', self.token)
                self.commit_sent = True
                self.deadline = time.monotonic() + 5
                self.status.set('Tx 완료 · Rx 광복호 일치 · 두 축 서보 쓰기 응답 대기')
        elif kind == 'applied' and self.phase == 'optical':
            if not self.commit_sent:
                self.clear_servo_pose('승인과 대응하지 않는 Rx 서보 응답')
                self.stop('PC의 적용 승인 전에 Rx 서보 응답이 도착했습니다.')
                return
            self.servo_rows = event.get('servo_writes')
            try:
                self.write_pose = optical_servo_writes(event)
            except ValueError as exc:
                self.stop(str(exc))
                return
            self.show_verification()
            if (event.get('rx_payload_bits') != self.decoded_payload
                    or (event.get('pan'), event.get('tilt')) != self.goal or self.write_pose != self.goal):
                self.stop('Rx 서보 쓰기와 검증한 광명령이 일치하지 않습니다.')
                return
            self.applied_pose(*self.write_pose)
            self.rx_done = True
            self.finish_if_confirmed()

    def verification_timeout(self):
        if self.optical_only:
            return '광송신만 · Tx 송신 또는 OFF 응답 시간 초과'
        if self.commit_sent:
            return '적용 승인 후 Rx 두 축의 서보 쓰기 응답 시간 초과'
        if self.phase == 'optical':
            if not self.tx_done:
                return 'Tx 송신 완료와 종료 OFF 확인 시간 초과'
            if not self.wave.end_received:
                return 'Tx 송신 완료 · Rx 전압 기록 종료 응답 시간 초과'
            return 'Rx 전압 기록 완료 · 프레임 복호 응답 시간 초과'
        return 'OOK 전송 준비 응답 시간 초과'

    def finish_if_confirmed(self):
        if self.tx_done and self.rx_done:
            self.log_verification(self.token, True, '')
            self.phase = self.token = None
            self.status.set('OOK 수신 성공 · Rx 광복호 및 서보 명령 적용 확인')

    def start_pattern(self, phase):
        self.app.ook.check_ready()
        self.phase = phase
        self.deadline = time.monotonic() + 9 + len(self.bits) * self.bit_ms / 1000
        self.status.set('8 ms 광명령 송신 중' if self.optical_only else 'OOK 전송 중 · Rx 전압 기록 중')
        if not self.app.send(dict(cmd='laser_pattern', request_id=self.token,
                                  bits=self.bits, bit_ms=self.bit_ms, repeats=1)):
            self.stop('광프레임 송신 요청 실패')

    def event(self, event):
        if self.off_token and event.get('event') == 'ready':
            self.app.send(dict(cmd='laser', value=0, request_id=self.off_token))
        if self.off_token and event.get('request_id') == self.off_token:
            self.record(event)
            if event.get('event') == 'laser' and event.get('laser_gpio_level') == 0:
                self.off_status.set('Tx OFF 확인')
                self.off_token = None
            return
        if not self.optical:
            return
        kind = event.get('event')
        if (kind in ('outputs_off', 'hello', 'ready', 'agent') or
                (kind == 'network' and event.get('port') == 7600 and event.get('state') != 'connected')):
            self.stop('Tx 연결 또는 출력 상태가 바뀌어 광송신을 중지했습니다.')
            return
        if event.get('request_id') != self.token:
            if kind in ('laser', 'laser_pattern'):
                # A delayed confirmation of our own previous stop is already OFF.
                if not (kind == 'laser' and event.get('laser_gpio_level') == 0 and
                        str(event.get('request_id')).endswith('-stop')):
                    self.stop('다른 Tx 출력 명령이 들어와 광송신을 중지했습니다.')
            return
        self.record(event)
        try:
            if self.wave is not None and kind == 'laser_pattern':
                self.wave.tx_event(event)
            if kind == 'error':
                self.stop('Tx 오류 · ' + event.get('message', ''))
            elif kind == 'laser' and self.phase in ('off', 'continuous_tx_off'):
                if event.get('laser_gpio_level') != 0:
                    self.stop('Tx OFF 응답을 확인하지 못했습니다.')
                    return
                if self.optical_only:
                    self.start_pattern('continuous_tx')
                    return
                self.phase = 'arming'
                self.deadline = time.monotonic() + 5
                self.rx.arm_angle(self.token, self.bit_ms)
                self.arm_sent = True
                self.status.set('Rx 광수신 준비 중…')
            elif kind == 'laser_pattern' and self.phase in ('optical', 'continuous_tx') and event.get('state') != 'started':
                off = event.get('off_call_done_ms')
                if (event.get('state') != 'completed' or event.get('simulated') is not False
                        or type(off) not in (int, float) or not math.isfinite(off) or off < len(self.bits) * self.bit_ms
                        or event.get('settings') != dict(bits=self.bits, bit_ms=self.bit_ms, repeats=1)):
                    self.stop('Tx 송신 완료 또는 종료 OFF를 확인하지 못했습니다.')
                    return
                trace = event.get('trace')
                if (not isinstance(trace, list) or len(trace) != len(self.bits)
                        or any(not isinstance(row, dict) or type(row.get('index')) is not int
                               or row['index'] != i or type(row.get('level')) is not int
                               or row['level'] != int(bit) for i, (row, bit) in enumerate(zip(trace, self.bits)))):
                    self.stop('Tx GPIO 비트 기록과 요청한 프레임이 다릅니다.')
                    return
                if self.optical_only:
                    self.phase = self.token = None
                    self.status.set('Tx 광명령 전송 완료 · Rx 수신각은 SSH 연결 시 별도 표시')
                elif not self.tx_done:
                    self.tx_done = True
                    if self.wave.end_received:
                        self.stop('Tx 송신 완료 확인 전에 Rx 전압 기록이 이미 종료되었습니다.')
                        return
                    self.rx.send('finish_angle', self.token)
                    self.deadline = time.monotonic() + 9
                    self.status.set('Tx 송신 완료 · Rx 전압 기록 종료 및 프레임 복호 대기')
        except (ValueError, OSError) as exc:
            self.stop(str(exc))

    def drain_samples(self, rx):
        # After the operator stops, only consume telemetry for the old request.
        # Late decode/approval events cannot resume servo commands.
        for _ in range(rx.events.qsize()):
            event = rx.events.get_nowait()
            if event.get('kind') in ('armed', 'angle_samples', 'angle_samples_end'):
                try:
                    if event['kind'] == 'armed':
                        if self.wave is not None and self.wave.token == event.get('token'):
                            self.wave.tx_event(event)
                    else:
                        self.wave_packet(event)
                except (OSError, ValueError) as exc:
                    self.rx_status.set(f'Rx 파형 저장 오류 · {exc}')

    def release_wave(self, *, closing=False):
        if self.draining_rx is not None:
            rx = self.draining_rx
            self.drain_samples(rx)
            if self.wave is not None and (closing or rx.terminal_error or time.monotonic() >= self.drain_until):
                self.finish_wave()
            if self.wave is None:
                rx.close()
                self.draining_rx = None

    def tick(self):
        if self.wave_review is not None:
            self.wave_review.poll()
        self.release_wave()
        if not self.selected:
            return
        ook = self.app.ook
        if not ook.online:
            self.prepared = False
        elif (not self.prepared and not ook.busy and not ook.pending and not self.phase and not self.off_token
              and not self.app.stationary.active and not self.app.stationary.preparing
              and not self.app.timing.active and not self.app.timing.preparing and not self.app.timing.profile.running):
            self.prepared = True
            ook.prepare()
        if self.rx:
            try:
                while True:
                    self.on_rx(self.rx.events.get_nowait())
            except queue.Empty:
                pass
            except (ValueError, OSError) as exc:
                self.stop(str(exc))
            if self.rx.terminal_error:
                detail = self.rx.terminal_error
                if not self.optical_only and (not self.continuous_token or self.phase == 'continuous_stop'):
                    self.stop(f'Rx SSH 연결 종료 · {detail}')
                self.rx_status.set(detail)
                self.rx.close()
                self.rx = None
                self.clear_servo_pose('SSH 연결 종료')
                if self.continuous_token:
                    self.listener_status.set('상시 수신 · SSH 관측 끊김 · 재연결하면 마지막 수신각을 표시합니다.')
        if self.wave is not None and self.wave_outcome is not None and (
                not self.rx or time.monotonic() >= self.drain_until):
            self.finish_wave()
        if self.phase == 'check_pause' and time.monotonic() >= self.check_due:
            try:
                self.next_check_step()
            except (ValueError, OSError) as exc:
                self.stop(str(exc))
        elif self.phase and self.phase != 'check_pause' and time.monotonic() > self.deadline:
            self.stop(self.verification_timeout() if self.optical else '응답 시간 초과 · Rx 서보 적용 상태를 확인하세요.')
        elif self.optical and (not self.app.current or time.monotonic()-self.app.current[2] > 2):
            self.stop('Tx 카메라 영상 수신 중단')

    def leave(self):
        self.selected = self.prepared = False
        if self.phase:
            self.stop('탭을 닫아 시연 중지')
        if self.rx:
            if self.wave is not None and self.wave_outcome is not None:
                self.draining_rx = self.rx
            else:
                self.rx.close()
            self.rx = None
            self.clear_servo_pose('Rx 미연결')
            self.rx_status.set('Rx 미연결')
            if self.continuous_token:
                self.listener_status.set('상시 수신 · SSH 미연결')
