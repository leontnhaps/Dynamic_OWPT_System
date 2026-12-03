"""Controls for collecting a Tx angle grid at one stationary Rx location."""
import math
import tkinter as tk
from tkinter import ttk

from common.control_timing import PRIMARY_CONTROL_PERIOD_S
from common.trajectory_grid import GridSpec
from common.tx_setup import TX_OPERATING_LIMITS


CENTRAL_TILT_OFFSET_DEG = -2


class GridView(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=6)
        self.app = app
        demo = app.angle_demo
        defaults = dict(dataset='orbit01', point='1', step_deg='10', voltage_mode='center_third',
                        period_s=f'{PRIMARY_CONTROL_PERIOD_S:.3f}', settle_s='0.5',
                        off_s='10', on_s='1', pan_min='0', pan_max='0', tilt_min='0', tilt_max='0')
        self.fields = {key: tk.StringVar(self, value=value) for key, value in defaults.items()}
        self.status = tk.StringVar(self, value='Rx를 고정하고, 미리보기에서 Rx가 보이는 Tx 각도 범위를 지정하세요.')
        self.live = tk.StringVar(self)
        self.peak_text = tk.StringVar(self)
        self.plan = tk.StringVar(self)
        self.coverage = tk.StringVar(self)
        self._editable = []

        def row():
            frame = ttk.Frame(self)
            frame.pack(fill='x', pady=2)
            return frame

        def button(frame, title, command):
            widget = ttk.Button(frame, text=title, command=command)
            widget.pack(side='left', padx=2)
            self._editable.append(widget)

        def field(frame, title, var, width=6, **kwargs):
            ttk.Label(frame, text=title).pack(side='left', padx=(6, 3))
            widget = ttk.Entry(frame, textvariable=var, width=width, **kwargs)
            widget.pack(side='left', padx=(0, 4))
            self._editable.append(widget)

        rx = row()
        field(rx, 'Rx SSH', demo.target, 24)
        field(rx, '비밀번호 (키 인증은 빈칸)', demo.password, 13, show='*')
        button(rx, 'SSH 연결', self.connect_rx)
        button(rx, '상시 수신 끄기', self._stop_listener)
        ttk.Label(rx, textvariable=demo.rx_status).pack(side='left', padx=5)
        ttk.Label(rx, textvariable=demo.listener_status).pack(side='left')

        tx = row()
        button(tx, 'Tx·카메라 준비', self.prepare)
        button(tx, 'IR ON (야간)', lambda: demo.tx_controls.camera_ir(1))
        button(tx, 'IR OFF (주간)', lambda: demo.tx_controls.camera_ir(0))
        ttk.Label(tx, textvariable=demo.tx_controls.ir_state).pack(side='left', padx=5)
        ttk.Label(tx, textvariable=demo.tx_controls.notice).pack(side='left')

        orbit = row()
        field(orbit, '데이터셋 이름', self.fields['dataset'], 16)
        field(orbit, '지점 번호', self.fields['point'])
        field(orbit, '지점 간 위상차 (°)', self.fields['step_deg'])
        field(orbit, '학습 제어 주기 (s)', self.fields['period_s'])
        button(orbit, '다음 지점', self.next_point)
        button(orbit, '저장 폴더 열기', self.open_folder)

        angles = row()
        for axis in ('pan', 'tilt'):
            field(angles, f'Tx {axis.title()} (°)', self.fields[axis + '_min'], 5)
            field(angles, '~', self.fields[axis + '_max'], 5)
        ttk.Label(angles, text='모서리 확인 (Pan / Tilt)').pack(side='left', padx=6)
        for p, t in (('min', 'min'), ('max', 'min'), ('max', 'max'), ('min', 'max')):
            title = f'{"최소" if p == "min" else "최대"} / {"최소" if t == "min" else "최대"}'
            button(angles, title, lambda p=p, t=t: self._preview_corner(p, t))

        sampling = row()
        ttk.Label(sampling, text='전압 측정 구역').pack(side='left', padx=(6, 3))
        central_label = f'중앙 1/3 · Tx Tilt {CENTRAL_TILT_OFFSET_DEG}° 이동'
        for label, value in ((central_label, 'center_third'), ('전체', 'full')):
            option = ttk.Radiobutton(sampling, text=label, value=value, variable=self.fields['voltage_mode'])
            option.pack(side='left', padx=2)
            self._editable.append(option)
        ttk.Label(sampling, textvariable=self.coverage).pack(side='left', padx=8)

        timing = row()
        field(timing, '안정화 (s)', self.fields['settle_s'])
        field(timing, '지점별 OFF (s)', self.fields['off_s'])
        field(timing, '각도별 ON (s)', self.fields['on_s'])
        ttk.Label(timing, textvariable=self.plan).pack(side='left', padx=6)

        action = row()
        button(action, '현재 지점 수집 시작', self.start_scan)
        ttk.Button(action, text='중지 · 레이저 OFF', command=self.stop_scan).pack(side='left', padx=2)
        self.progress = ttk.Progressbar(action, mode='determinate', length=190)
        self.progress.pack(side='left', padx=6)
        ttk.Label(action, textvariable=self.live).pack(side='left')
        peak_row = row()
        button(peak_row, '저장된 지점 최대 전압 보기', self.show_saved_peak)
        ttk.Label(peak_row, textvariable=self.peak_text).pack(side='left', padx=5)
        ttk.Label(self, textvariable=self.status, wraplength=1100).pack(anchor='w', padx=5)
        for var in self.fields.values():
            var.trace_add('write', self._show_plan)
        for key in ('dataset', 'point'):
            self.fields[key].trace_add('write', lambda *_: self.peak_text.set(''))
        self._show_plan()

    def lock(self, locked):
        for widget in self._editable:
            widget.state(['disabled' if locked else '!disabled'])

    def _stop_listener(self):
        demo = self.app.angle_demo
        demo.set_listening(False)
        self.status.set(demo.status.get())

    def grid_spec(self):
        try:
            angles = {key: int(self.fields[key].get()) for key in TX_OPERATING_LIMITS}
            point = int(self.fields['point'].get())
            step = float(self.fields['step_deg'].get())
            period = float(self.fields['period_s'].get())
        except ValueError:
            raise ValueError('지점 번호와 Tx 각도는 정수, 위상차와 주기는 숫자로 입력하세요.') from None
        for axis in ('pan', 'tilt'):
            lo, hi = axis + '_min', axis + '_max'
            if not TX_OPERATING_LIMITS[lo] <= angles[lo] <= angles[hi] <= TX_OPERATING_LIMITS[hi]:
                raise ValueError(f'Tx {axis.title()} 범위는 {TX_OPERATING_LIMITS[lo]}° ~ '
                                 f'{TX_OPERATING_LIMITS[hi]}° 안에서 최소, 최대 순서로 입력하세요.')
        mode = self.fields['voltage_mode'].get()
        return GridSpec(point=point, step_deg=step, period_s=period, voltage_mode=mode,
                        voltage_tilt_offset_deg=CENTRAL_TILT_OFFSET_DEG if mode == 'center_third' else 0,
                        **angles)

    def _preview_corner(self, pan, tilt):
        try:
            spec = self.grid_spec()
            self.manual_move(getattr(spec, 'pan_' + pan), getattr(spec, 'tilt_' + tilt))
        except ValueError as exc:
            self.status.set(str(exc))

    def _show_plan(self, *_):
        try:
            spec = self.grid_spec()
            settle, off, on = (float(self.fields[k].get()) for k in ('settle_s', 'off_s', 'on_s'))
            if not (0 <= settle <= 60 and 0.1 <= off <= 10 and 0.1 <= on <= 10):
                raise ValueError
            measured = spec.voltage_cell_count
            seconds = math.ceil(off + spec.cell_count * settle + measured * (on + settle))
            p0, p1, t0, t1 = spec.voltage_bounds
            image_light = 'ON' if spec.image_laser_on else 'OFF'
            self.coverage.set(f'전압 측정 Pan {p0}~{p1}° / Tilt {t0}~{t1}°'
                              f' ({p1 - p0 + 1}×{t1 - t0 + 1}) · 사진은 모두 레이저 {image_light}에서 촬영')
            self.plan.set(f'{spec.point}/{spec.point_count} 지점 · 위상 {spec.phase_deg:g}° · '
                          f'{spec.step_deg / spec.period_s:.2f}°/s · 사진 {spec.cell_count}장 / '
                          f'ON 전압 {measured}곳 · 최소 약 {seconds // 60}분 {seconds % 60}초')
        except (ValueError, OverflowError, ZeroDivisionError):
            self.coverage.set('')
            self.plan.set('지점, 각도 범위, 측정 시간을 확인하세요.')
