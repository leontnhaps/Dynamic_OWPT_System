"""M4-4 raw OOK tests and the M6-4 fixed-source receiver experiment."""
import json
import math
import time
import uuid
import queue
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from common.laser_pattern import pattern_settings
from common.arc_protocol import (ANGLE_TEST_BIT_MS, ANGLE_TEST_FRAMES, ANGLE_TEST_PERIOD_S,
                                 DEFAULT_BIT_MS, DEFAULT_PERIOD_S)
from common.tx_setup import TX_CAMERA_SETTINGS
from Tx.Controller.arduino_capture import ArduinoSerial, RxCapture, parse_reading, serial_ports
from Tx.Controller.pi_ook_rx import DEFAULT_RX_TARGET, PI_RECEIVER, PiSshReceiver, PiCapture
from Tx.Controller.ook_experiment_panel import OokExperimentMixin
from Tx.Controller.arc_sender import ArcSender
from common.ook_experiment import interval_value


class OokPanel(OokExperimentMixin, ttk.Frame):
    arc = None

    def __init__(self, parent, app):
        super().__init__(parent, padding=8)
        self.app = app
        self.init_experiment()
        self.online = False
        self.hardware = None
        self.pending = None
        self.run_id = None
        self.deadline = None
        self.output_requested = False
        self.logpath = None
        self.trial_paths = {}
        self.arduino = None
        self.capture = None
        self.rx_phase = None
        self.rx_deadline = None
        self.rx_start_sent = False
        self.rx_last_seen = None
        self.rx_last_ms = None
        self.trial_settings = None
        self.trial_id = None
        self.tx_state = None
        self.state = tk.StringVar(value='카메라 시작 / 상태 조회를 눌러 준비하세요. 자동 발사 없음.')
        ttk.Label(self, textvariable=self.state).pack(anchor='w')
        row = ttk.Frame(self); row.pack(fill='x', pady=5)
        for label, action in [('카메라 시작 / 상태 조회', self.prepare),
                              ('상태 조회', self.query_status),
                              ('레이저 ON', self.laser_on), ('레이저 OFF / 시험 중지', self.off),
                              ('IR LOW', lambda: self.ir(0)), ('IR HIGH', lambda: self.ir(1))]:
            ttk.Button(row, text=label, command=lambda fn=action: self.guard(fn)).pack(side='left', padx=3)
        row = ttk.Frame(self); row.pack(fill='x', pady=5)
        self.bits = tk.StringVar(value='10101010')
        self.bit_ms = tk.StringVar(value='500')
        self.repeats = tk.StringVar(value='1')
        for label, variable, width in [('ON/OFF 패턴', self.bits, 30),
                                       ('한 비트 길이(ms)', self.bit_ms, 8), ('반복', self.repeats, 5), ('측정(ms)', self.sample_ms, 5)]:
            ttk.Label(row, text=label).pack(side='left', padx=3)
            ttk.Entry(row, textvariable=variable, width=width).pack(side='left')
        ttk.Button(row, text='패턴 송신', command=lambda: self.guard(self.start)).pack(side='left', padx=6)
        row = ttk.Frame(self); row.pack(fill='x', pady=3)
        self.rx_port = tk.StringVar()
        self.rx_save = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text='Rx 수신 자동 저장', variable=self.rx_save).pack(side='left')
        self.rx_ssh_target = tk.StringVar(value=DEFAULT_RX_TARGET)
        ttk.Entry(row, textvariable=self.rx_ssh_target, width=23).pack(side='left', padx=3)
        ttk.Button(row, text='Pi SSH 연결', command=lambda: self.guard(self.connect_pi_rx)).pack(side='left')
        ttk.Label(row, text='COM 포트').pack(side='left', padx=3)
        self.port_box = ttk.Combobox(row, textvariable=self.rx_port, width=12)
        self.port_box.pack(side='left')
        for label, action in [('포트 새로고침', self.refresh_ports), ('Arduino 연결', self.connect_rx),
                              ('연결 해제', self.disconnect_rx)]:
            ttk.Button(row, text=label, command=lambda fn=action: self.guard(fn)).pack(side='left', padx=3)
        self.rx_status = tk.StringVar(value='Rx 미연결 · Pi + INA219는 Pi SSH 연결을 선택하세요.')
        self.saved_status = tk.StringVar(value='Pi 수신 저장: captures/M6-4/ · Arduino 수신 저장: captures/M4-4/')
        ttk.Label(self, textvariable=self.rx_status, wraplength=1100).pack(anchor='w')
        ttk.Label(self, textvariable=self.saved_status, wraplength=1100).pack(anchor='w')
        self.build_experiment_controls()
        arc_row = ttk.Frame(self)
        arc_row.pack(fill='x', pady=3)
        self.arc_bit_ms = tk.StringVar(value=str(DEFAULT_BIT_MS))
        self.arc_period_s = tk.StringVar(value=f'{DEFAULT_PERIOD_S:g}')
        self.arc_steps = tk.StringVar(value='180')
        self.arc_pair = tk.StringVar()
        self.arc_mode = tk.StringVar(value='A')
        ttk.Label(arc_row, text='비교 ID').pack(side='left', padx=3)
        ttk.Entry(arc_row, textvariable=self.arc_pair, width=12).pack(side='left')
        ttk.Label(arc_row, text='조건').pack(side='left', padx=3)
        ttk.Combobox(arc_row, textvariable=self.arc_mode, values=('A', 'B'),
                     state='readonly', width=3).pack(side='left')
        for label, variable in [('비트(ms)', self.arc_bit_ms), ('1° 간격(s)', self.arc_period_s),
                                ('마지막 단계', self.arc_steps)]:
            ttk.Label(arc_row, text=label).pack(side='left', padx=3)
            ttk.Entry(arc_row, textvariable=variable, width=5).pack(side='left')
        ttk.Button(arc_row, text='반원 2번 · 광프레임 송신',
                   command=lambda: self.guard(self.start_arc)).pack(side='left', padx=6)
        ttk.Button(arc_row, text='고정각 수신 · 12 ms × 30회',
                   command=lambda: self.guard(self.start_angle_reception)).pack(side='left', padx=3)
        ttk.Label(self, text='1=ON, 0=OFF · Pi에서 송신 · 시험 종료 시 OFF · 자동 저장은 WAIT 대기 없음\n'
                  '속도 시험은 전압을 기록합니다. 반원 시험은 별도 실행한 Rx 프로그램에서 조건별 Pan 명령을 적용합니다.').pack(anchor='w')

    @property
    def busy(self):
        return (self.experiment is not None or self.output_requested or self.run_id is not None
                or self.rx_phase is not None or (self.arc is not None and self.arc.active))

    @property
    def using_pi_rx(self):
        return getattr(self.arduino, 'source', None) == PI_RECEIVER

    @property
    def stage_name(self):
        return 'M6-4' if self.using_pi_rx else 'M4-4'

    def guard(self, fn):
        try:
            fn()
        except ValueError as exc:
            messagebox.showerror('M4-4', str(exc))
        except OSError as exc:
            if self.capture:
                self.abort_capture('operation_error')
            messagebox.showerror('M4-4', str(exc))

    def refresh_ports(self):
        ports = serial_ports()
        self.port_box.configure(values=ports)
        if not self.rx_port.get() and len(ports) == 1:
            self.rx_port.set(ports[0])

    def check_rx_change(self):
        if self.busy:
            raise ValueError('시험 중지 후 Rx 연결을 변경하세요.')
        if self.arduino is not None:
            if self.arduino.worker.is_alive():
                raise ValueError('기존 Rx 연결을 해제하고 잠시 기다리세요.')
            self.arduino = None

    def connect_pi_rx(self):
        self.check_rx_change()
        target = self.rx_ssh_target.get().strip()
        password = simpledialog.askstring('Rx SSH 연결', f'{target}\nSSH 비밀번호 (키 인증은 빈칸)', show='*', parent=self)
        if password is None:
            return
        self.arduino = PiSshReceiver(target, password)
        self.rx_status.set('Rx Pi SSH 연결 중…')

    def connect_rx(self):
        self.check_rx_change()
        port = self.rx_port.get().strip()
        if not port:
            raise ValueError('Arduino COM 포트를 선택하세요.')
        self.arduino = ArduinoSerial(port)
        self.rx_status.set('Arduino 연결 중 · 보드 초기화 대기…')

    def disconnect_rx(self):
        reason = 'rx_disconnected' if self.using_pi_rx else 'arduino_disconnected'
        if self.experiment and not self.capture:
            self.cancel_experiment(reason)
        if self.capture:
            self.abort_capture(reason)
        if self.arduino:
            self.arduino.close()
        self.rx_status.set('Rx 연결 해제')

    def finish_capture(self, reason):
        if (self.using_pi_rx and self.capture and self.rx_phase != 'stopping_rx'
                and reason in ('completed', 'tx_timing_overrun')):
            if self.arduino.connected:
                try:
                    self.arduino.send('stop', self.trial_id)
                    self.rx_phase = 'stopping_rx'
                    self.rx_stop_reason = reason
                    self.rx_deadline = time.monotonic() + 5
                    return
                except OSError:
                    pass
            reason = 'rx_stop_failed'
        capture, self.capture = self.capture, None
        was_stopping = self.rx_phase == 'stopping_rx'
        self.rx_phase = self.rx_deadline = None
        self.rx_start_sent = False
        if self.arduino and self.arduino.connected and not was_stopping:
            try:
                if self.using_pi_rx:
                    if capture:
                        self.arduino.send('stop', self.trial_id)
                else:
                    self.arduino.send('stop')
            except OSError:
                pass
        if capture:
            try:
                capture.finish(reason, self.tx_state)
                self.saved_status.set(f'저장 완료 ({reason}, {capture.rows}행): {capture.folder}')
            except OSError as exc:
                self.saved_status.set(f'저장 오류 · 일부 파일만 남았을 수 있음: {exc}')
                reason = 'recording_error'
        self.trial_finished(reason)

    def abort_capture(self, reason):
        # Cancel before consuming any more serial records. OFF remains independent
        # of disk/USB failures; late serial messages cannot launch a pattern.
        # Cancel the queue before OFF, even if writing run.json fails.
        try:
            self.cancel_experiment(reason)
        except OSError:
            pass
        self.rx_phase = None
        self.deadline = None
        self.run_id = None
        try:
            if self.request(dict(cmd='laser', value=0)):
                self.state.set('시험 중단 / OFF 응답 대기: ' + reason)
        except OSError as exc:
            self.state.set('OFF 요청/기록 오류 · 장치 상태 확인 필요: ' + str(exc))
        finally:
            self.finish_capture(reason)

    def poll_rx(self):
        if self.arduino is None:
            return
        if self.using_pi_rx:
            self.poll_pi_rx()
            return
        for _ in range(200):
            try:
                event = self.arduino.events.get_nowait()
            except queue.Empty:
                break
            kind = event['kind']
            if kind == 'connected':
                self.rx_status.set(f"Arduino 연결됨: {event['port']} · 250000 baud")
            elif kind == 'error':
                self.rx_status.set('Arduino 오류: ' + event['message'])
                if self.capture:
                    self.abort_capture('arduino_error')
            if not self.capture:
                continue
            self.write_log(dict(event='arduino', **event))
            if kind == 'command_sent' and event.get('command') == f'raw {self.capture.sample_ms}' and event.get('token') == self.trial_id:
                self.rx_start_sent = True
                continue
            if kind != 'line' or not self.rx_start_sent:
                continue
            line = event['line']
            if line.startswith('OK RAW'):
                self.capture.confirm_interval(line)
                continue
            if line.startswith('ERR'):
                self.abort_capture('arduino_command_error')
                continue
            if line.startswith('M4-4 PV'):
                self.abort_capture('arduino_reset')
                continue
            try:
                reading = parse_reading(line)
            except (ValueError, OverflowError):
                self.capture.invalid_lines += 1
                self.abort_capture('invalid_arduino_record')
                continue
            if reading is None:
                continue
            if reading.get('sample_seq') is None or not self.capture.config['interval_confirmed']:
                self.abort_capture('firmware_mismatch')
                self.rx_status.set('Arduino 스케치를 최신 RAW2 / 250000 baud 버전으로 업로드하세요.')
                continue
            self.capture.write(event, reading)
            now = time.monotonic()
            # The UI can lag the reader; stale queued data must not arm TX.
            age = (time.monotonic_ns() - event['pc_receive_monotonic_ns']) / 1e9
            self.rx_last_seen = event['pc_receive_monotonic_ns'] / 1e9
            ms = reading['arduino_ms']
            if self.rx_last_ms is not None and ms < self.rx_last_ms and self.rx_last_ms - ms < 0x80000000:
                self.abort_capture('arduino_clock_reset')
                continue
            self.rx_last_ms = ms
            self.rx_status.set(f"Rx: {reading['state']} / {reading['level']} · PV={reading['pv_V']} V · "
                               f"ADC={reading['adc']} · {self.capture.rows}행 · 누락 {self.capture.missing_records}")
            if reading['clipped']:
                self.abort_capture('adc_clipped')
                continue
            # Raw voltage experiment: only confirm that fresh samples arrive.
            # Detector calibration and HIGH/LOW classification do not gate TX.
            if (self.rx_phase == 'recording_start' and reading['state'] != 'IDLE'
                    and reading['pv_V'] is not None and age < 1.0):
                self.first_rx_sample(now)
        if self.capture and not self.arduino.worker.is_alive():
            self.abort_capture('arduino_connection_lost')

    def first_rx_sample(self, now):
        if not self.online or self.pending or not self.app.current or now - self.app.current[2] > 2:
            self.abort_capture('tx_not_ready')
            return
        delay = (self.capture.config.get('experiment') or {}).get('launch_delay_ms', 0)
        if delay:
            self.rx_phase = 'launch_delay'
            self.rx_deadline = now + delay / 1000
        else:
            self.rx_phase = 'sending'
            self.rx_deadline = None
            self.transmit(self.trial_settings, self.trial_id)

    def poll_pi_rx(self):
        receiver = self.arduino
        if receiver.terminal_error:
            message = receiver.terminal_error
            if self.capture:
                self.abort_capture('rx_ssh_error')
            elif self.experiment:
                self.cancel_experiment('rx_ssh_error')
            self.rx_status.set('Rx SSH 오류: ' + message)
            return
        latest = None
        for _ in range(512):
            try:
                event = receiver.events.get_nowait()
            except queue.Empty:
                break
            kind = event['kind']
            if kind == 'ready':
                self.rx_status.set(f'Rx Pi 연결됨: {receiver.port} · INA219 I²C 3 / 0x40')
            if not self.capture or event.get('token') != self.trial_id:
                continue
            if kind != 'sample':
                self.write_log(dict(event='pi_rx', **event))
            if kind == 'error':
                self.abort_capture('rx_ssh_error')
                self.rx_status.set('Rx SSH 오류: ' + event.get('message', 'INA219'))
                return
            if kind == 'started':
                self.capture.confirm(event)
            elif kind == 'sample':
                self.capture.write_sample(event)
                latest = event['bus_raw'] * .004
                self.rx_last_seen = event['pc_receive_monotonic_ns'] / 1e9
                now = time.monotonic()
                if self.capture.clipped_rows:
                    self.abort_capture('adc_clipped')
                elif self.rx_phase == 'recording_start' and receiver.connected and now - self.rx_last_seen < 1:
                    self.first_rx_sample(now)
            elif kind == 'stopped':
                if self.rx_phase == 'stopping_rx':
                    self.finish_capture(self.rx_stop_reason)
                else:
                    self.abort_capture('rx_stopped_early')
        if latest is not None and self.capture:
            self.rx_status.set(f'Rx Pi · PV={latest:.3f} V · {self.capture.rows}행 · 누락 {self.capture.missing_records}')

    def request(self, cmd):
        token = 'm4-4-' + uuid.uuid4().hex
        if self.app.send(dict(cmd, request_id=token)):
            self.pending = (token, time.monotonic(), 'laser_off' if cmd.get('cmd')=='laser' and cmd.get('value')==0 else cmd['cmd'])
            return token
        return None

    def check_ready(self, for_experiment=False):
        if not self.online or not self.hardware or self.pending:
            raise ValueError('Pi 연결 및 상태 조회 응답을 확인하세요.')
        frame = self.app.current
        if not frame or time.monotonic() - frame[2] > 2:
            raise ValueError('카메라 시작 후 최근 영상을 확인하세요.')
        active = self.output_requested or self.run_id is not None or self.rx_phase is not None
        if (active or (self.arc is not None and self.arc.active)
                or (self.experiment is not None and not for_experiment) or self.hardware.get('pattern_active')):
            raise ValueError('레이저 OFF / 시험 중지 후 다시 실행하세요.')

    def start_arc(self):
        self.check_ready()
        if self.hardware.get('simulated') is not False or 'laser_pattern' not in self.hardware.get('capabilities', []):
            raise ValueError('실제 Tx Pi를 연결하고 카메라 시작 / 상태 조회를 누르세요.')
        if self.arduino and (self.arduino.connected or self.arduino.worker.is_alive()):
            raise ValueError('기존 Rx 연결 해제 후 Rx 터미널에서 반원 측정을 먼저 시작하세요.')
        log_path = (self.app.stage_dir('M6-4') /
                    ('arc_tx_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:6] + '.jsonl'))

        def record(event):
            with log_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(event, pc_unix_ns=time.time_ns()), ensure_ascii=False) + '\n')

        self.arc = ArcSender(self.app.send, record, self.experiment_status.set,
                             float(self.arc_bit_ms.get()), float(self.arc_period_s.get()), int(self.arc_steps.get()),
                             pair_id=self.arc_pair.get(), mode=self.arc_mode.get())
        self.arc.start()
        self.saved_status.set(f'광프레임 Tx 기록: {log_path}')

    def start_angle_reception(self):
        self.check_ready()
        self.arc_bit_ms.set(str(ANGLE_TEST_BIT_MS))
        self.arc_period_s.set(str(ANGLE_TEST_PERIOD_S))
        self.arc_steps.set(str(ANGLE_TEST_FRAMES))
        self.arc_mode.set('A')
        self.start_arc()

    def check_arc_finished(self):
        if self.arc is not None and self.arc.phase == 'done':
            # An unconfirmed OFF blocks all further patterns until an explicit OFF/status succeeds.
            self.output_requested = not self.arc.off_confirmed
            self.arc = None

    def query_status(self):
        if self.busy or self.pending:
            raise ValueError('진행 중인 시험을 중지하거나 응답을 기다리세요.')
        self.request(dict(cmd='hardware_status'))

    def prepare(self):
        if self.busy or self.pending:
            raise ValueError('진행 중인 명령을 중지하거나 응답을 기다리세요.')
        if self.app.send(dict(cmd='preview', enable=True, **TX_CAMERA_SETTINGS)):
            self.request(dict(cmd='hardware_status'))

    def laser_on(self):
        self.check_ready()
        if self.request(dict(cmd='laser', value=1)):
            self.output_requested = True
            self.state.set('레이저 ON 응답 대기')

    def ir(self, level):
        if self.busy or self.pending:
            raise ValueError('레이저 OFF 및 응답 확인 후 IR을 변경하세요.')
        return self.request(dict(cmd='ir_cut', level=level))

    def off(self):
        if self.arc is not None and self.arc.active:
            self.arc.stop('user_stop')
            self.check_arc_finished()
            return
        try:
            self.cancel_experiment('user_stop')
        except OSError:
            pass
        # Available during pending requests; stale responses no longer match.
        if self.capture:
            self.abort_capture('user_stop')
            return
        if self.request(dict(cmd='laser', value=0)):
            self.state.set('중지 / OFF 응답 대기')

    def start(self):
        self.check_ready()
        if 'laser_pattern' not in self.hardware.get('capabilities', []):
            raise ValueError('Pi도 M4-4 코드로 업데이트하고 재시작하세요.')
        settings = pattern_settings(dict(bits=self.bits.get().strip(),
                                         bit_ms=float(self.bit_ms.get()), repeats=int(self.repeats.get())))
        self.begin_trial(settings, interval_value(self.sample_ms.get()))

    def begin_trial(self, settings, sample_ms, folder=None, experiment=None):
        save_rx = experiment is not None or self.rx_save.get()
        if save_rx and (self.arduino is None or not self.arduino.connected):
            raise ValueError('Rx Pi SSH 또는 Arduino를 연결하세요. 원시 송신만 하려면 수신 자동 저장을 해제하세요.')
        token = 'm4-4-' + uuid.uuid4().hex
        folder = folder or self.app.stage_dir(self.stage_name) / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + token[-6:])
        folder.mkdir()
        self.logpath = folder / 'events.jsonl'
        self.trial_paths[token] = self.logpath
        self.write_log(dict(event='requested', request_id=token, settings=settings, hardware=self.hardware))
        if save_rx:
            capture_type = PiCapture if self.using_pi_rx else RxCapture
            self.capture = capture_type(folder, settings, self.arduino.port, token, sample_ms, experiment)
            self.saved_status.set(f'기록 중: {folder}')
            self.trial_settings, self.trial_id = settings, token
            self.tx_state = 'not_sent'
            self.rx_last_seen = self.rx_last_ms = None
            self.rx_start_sent = False
            self.rx_phase = 'off'
            self.rx_deadline = time.monotonic() + 5
            if not self.request(dict(cmd='laser', value=0)):
                self.finish_capture('off_request_failed')
                return
            self.state.set('자동 저장 준비: 레이저 OFF 응답 대기')
            return
        self.transmit(settings, token)

    def transmit(self, settings, token):
        self.write_log(dict(event='pattern_send_requested', request_id=token, settings=settings))
        if self.app.send(dict(cmd='laser_pattern', request_id=token, **settings)):
            self.tx_state = 'requested'
            self.run_id = token
            self.pending = (token, time.monotonic(), 'laser_pattern')
            self.deadline = time.monotonic() + len(settings['bits']) * settings['repeats'] * settings['bit_ms'] / 1000 + 5
            self.output_requested = True
            self.state.set('패턴 송신 응답 대기')
        else:
            self.write_log(dict(event='send_failed', request_id=token))
            self.finish_capture('tx_send_failed')

    def write_log(self, event):
        path = self.trial_paths.get(event.get('request_id'), self.logpath)
        if path:
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(event, gui_unix_ns=time.time_ns()), ensure_ascii=False) + '\n')

    def event(self, event):
        try:
            self.handle_event(event)
            if self.arc is not None and self.arc.active:
                if not self.online:
                    self.arc.complete(False, 'pi_disconnected')
                elif event.get('event') in ('outputs_off', 'agent', 'ready', 'hello'):
                    self.arc.stop('external_output_or_session_change')
                elif event.get('event') == 'laser' and event.get('request_id') != self.arc.token:
                    self.arc.stop('external_laser_command')
                else:
                    self.arc.handle_event(event)
        except OSError as exc:
            if self.arc is not None:
                self.arc.stop('recording_error')
            if self.capture:
                self.abort_capture('recording_error')
            self.rx_status.set('이벤트 저장 오류: ' + str(exc))
        finally:
            self.check_arc_finished()

    def handle_event(self, event):
        kind = event.get('event')
        # Keep terminal GPIO traces even if the user already stopped capture.
        if kind == 'laser_pattern' and event.get('request_id') in self.trial_paths:
            self.write_log(event)
        if kind in ('hello', 'agent', 'ready'):
            self.online = kind == 'ready' or event.get('agent_state', event.get('state')) == 'connected'
            self.hardware = None
            if self.online:
                self.request(dict(cmd='hardware_status'))
        disconnected = (kind == 'network' and event.get('port') == 7600 and event.get('state') != 'connected') or (
            kind in ('hello', 'agent') and not self.online)
        if disconnected:
            self.cancel_experiment('pi_disconnected')
            if self.capture:
                self.finish_capture('pi_disconnected')
            self.write_log(dict(event='connection_lost', request_id=self.run_id))
            self.online = False; self.hardware = None; self.pending = None
            self.run_id = None; self.deadline = None; self.output_requested = False
            self.state.set('연결 끊김 · 실제 소등 상태는 확인되지 않음')
            return
        if kind == 'laser_pattern' and event.get('request_id') == self.run_id:
            self.tx_state = event.get('state')
            self.state.set('패턴: ' + event.get('state', '?') + ' · GPIO 명령 기록이며 광출력 미측정')
            if event.get('state') != 'started':
                self.run_id = None; self.deadline = None
                self.output_requested = event.get('state') == 'off_unconfirmed'
                if self.hardware:
                    self.hardware['pattern_active'] = False
                if self.capture:
                    if event.get('state') == 'completed':
                        self.rx_phase = 'tail'
                        self.rx_deadline = time.monotonic() + 2.5
                    elif event.get('state') == 'timing_overrun':
                        off_ms = event.get('off_call_done_ms')
                        confirmed = (isinstance(off_ms, (int, float)) and not isinstance(off_ms, bool)
                                     and math.isfinite(off_ms) and off_ms >= 0)
                        if confirmed:
                            self.finish_capture('tx_timing_overrun')
                        else:
                            self.output_requested = True
                            self.abort_capture('tx_off_unconfirmed')
                    else:
                        self.finish_capture('tx_' + event.get('state', 'unknown'))
        if not self.pending or event.get('request_id') != self.pending[0]:
            return
        operation = self.pending[2]
        self.pending = None
        if kind == 'error':
            self.write_log(event)
            self.state.set('요청 오류: ' + event.get('message', ''))
            if self.capture:
                self.abort_capture('pi_request_error')
            elif operation in ('laser', 'laser_pattern'):
                self.off()
            return
        if kind == 'hardware':
            self.hardware = event
            self.output_requested = event.get('laser_gpio_level') == 1 or event.get('pattern_active', False)
            self.state.set(('SIMULATION · ' if event.get('simulated') else '') +
                           f"GPIO 명령 상태: laser={event.get('laser_gpio_level')} · 실제 광출력 미측정")
        elif kind == 'laser':
            self.output_requested = event.get('laser_gpio_level') != 0
            self.state.set(f"레이저 GPIO 명령 상태: {event.get('laser_gpio_level')} · 실제 광출력 미측정")
            if self.capture and self.rx_phase == 'off' and operation == 'laser_off':
                if event.get('laser_gpio_level') != 0:
                    self.abort_capture('off_not_confirmed')
                    return
                try:
                    self.arduino.send(f'raw {self.capture.sample_ms}', self.trial_id)
                except OSError:
                    self.abort_capture('rx_start_failed')
                    return
                self.rx_phase = 'recording_start'
                self.rx_deadline = time.monotonic() + 5
                self.state.set('Rx 첫 전압 기록 확인 후 송신')

    def tick(self):
        try:
            self.tick_capture()
            self.tick_experiment()
            if self.arc is not None and self.arc.active:
                frame = self.app.current
                self.arc.tick(self.online and self.hardware and frame and time.monotonic() - frame[2] <= 2)
        except OSError as exc:
            if self.arc is not None:
                self.arc.stop('recording_error')
            else:
                self.abort_capture('recording_error')
            self.rx_status.set('수신/저장 오류: ' + str(exc))
        finally:
            self.check_arc_finished()

    def tick_capture(self):
        self.poll_rx()
        now = time.monotonic()
        if self.capture and self.rx_deadline and now > self.rx_deadline:
            if self.rx_phase == 'launch_delay':
                if not self.online or self.pending or not self.app.current or now-self.app.current[2]>2:
                    self.abort_capture('tx_not_ready')
                else:
                    self.rx_phase = 'sending'
                    self.rx_deadline = None
                    self.transmit(self.trial_settings, self.trial_id)
            elif self.rx_phase == 'tail':
                self.finish_capture('completed')
            elif self.rx_phase == 'stopping_rx':
                self.abort_capture('rx_stop_timeout')
            else:
                self.abort_capture('rx_preparation_timeout')
                self.rx_status.set('전압 기록 시작 실패 · Rx 연결 및 샘플링 설정을 확인하세요.')
        if (self.capture and self.rx_phase in ('launch_delay', 'sending', 'tail') and
                (self.rx_last_seen is None or now - self.rx_last_seen > 3)):
            self.abort_capture('rx_data_timeout')
        if self.pending and now - self.pending[1] > 5:
            operation = self.pending[2]
            self.pending = None
            self.write_log(dict(event='response_timeout', operation=operation))
            self.hardware = None
            if self.capture:
                self.abort_capture('pi_response_timeout')
            if self.busy:
                self.app.send(dict(cmd='laser', value=0))
            self.state.set('응답 시간 초과 · OFF 요청 · 상태 재조회 필요')
        if self.deadline and now > self.deadline:
            self.deadline = None
            self.off()

    def leave(self):
        if self.busy:
            self.off()

    def close(self):
        try:
            self.leave()
            if self.arc is not None and self.arc.active:
                # This window can no longer receive the pending OFF response.
                self.arc.complete(False, 'window_closed_before_off_ack')
        except OSError as exc:
            self.rx_status.set('종료 기록 오류: ' + str(exc))
        finally:
            self.check_arc_finished()
            if self.arduino:
                self.arduino.close()

