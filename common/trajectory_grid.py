"""Measured Tx command grids at successive stationary Rx positions."""
import csv
import json
import math
import operator
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp


CENTRAL_DIVISORS = {'center_third': 3, 'center_quarter': 4}
FLAT_IMAGE_LAYOUT = 'flat_images_v1'


@dataclass(frozen=True)
class GridSpec:
    point: int
    step_deg: float
    period_s: float
    pan_min: int
    pan_max: int
    tilt_min: int
    tilt_max: int
    voltage_mode: str = 'full'  # Older manifests measured the entire grid.
    voltage_tilt_offset_deg: int = 0  # Older central regions had no offset.

    def __post_init__(self):
        if not 0 < self.step_deg <= 360 or not math.isfinite(360 / self.step_deg):
            raise ValueError("지점 간격은 0°보다 크고 360° 이하여야 합니다.")
        if not math.isclose(self.point_count * self.step_deg, 360, rel_tol=1e-10):
            raise ValueError("360°를 같은 간격으로 나눌 수 있는 값을 입력하세요.")
        if not math.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("제어주기는 양수여야 합니다.")
        if type(self.point) is not int or not 1 <= self.point <= self.point_count:
            raise ValueError(f"지점 번호는 1~{self.point_count}입니다.")
        for low, high in ((self.pan_min, self.pan_max), (self.tilt_min, self.tilt_max)):
            if type(low) is not int or type(high) is not int or low > high:
                raise ValueError("각도 범위는 최솟값 ≤ 최댓값인 정수로 입력하세요.")
        if self.voltage_mode != 'full' and self.voltage_mode not in CENTRAL_DIVISORS:
            raise ValueError("알 수 없는 전압 측정 구역입니다.")
        if type(self.voltage_tilt_offset_deg) is not int:
            raise ValueError("전압 측정 구역의 Tilt 이동량은 정수여야 합니다.")

    @property
    def point_count(self):
        return round(360 / self.step_deg)

    @property
    def phase_deg(self):
        return (self.point - 1) * self.step_deg

    @property
    def cell_count(self):
        return (self.pan_max - self.pan_min + 1) * (self.tilt_max - self.tilt_min + 1)

    def contains(self, pan, tilt):
        return self.pan_min <= pan <= self.pan_max and self.tilt_min <= tilt <= self.tilt_max

    @property
    def image_laser_on(self):
        return self.voltage_mode == 'full'

    @property
    def voltage_bounds(self):
        if self.voltage_mode == 'full':
            return self.pan_min, self.pan_max, self.tilt_min, self.tilt_max

        divisor = CENTRAL_DIVISORS[self.voltage_mode]

        def center(low, high, offset=0):
            size = high - low + 1
            count = max(1, (size + divisor // 2) // divisor)
            start = low + (size - count) // 2 + offset
            start = max(low, min(start, high - count + 1))
            return start, start + count - 1

        return (*center(self.pan_min, self.pan_max),
                *center(self.tilt_min, self.tilt_max, self.voltage_tilt_offset_deg))

    @property
    def voltage_cell_count(self):
        pan_min, pan_max, tilt_min, tilt_max = self.voltage_bounds
        return (pan_max - pan_min + 1) * (tilt_max - tilt_min + 1)

    def measures_voltage(self, pan, tilt):
        pan_min, pan_max, tilt_min, tilt_max = self.voltage_bounds
        return pan_min <= pan <= pan_max and tilt_min <= tilt <= tilt_max

    def poses(self):
        pans = range(self.pan_min, self.pan_max + 1)
        for row, tilt in enumerate(range(self.tilt_min, self.tilt_max + 1)):
            for pan in (reversed(pans) if row % 2 else pans):
                yield pan, tilt


def _write_json(path, data):
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _save_voltage(path, stats, samples):
    if not samples or not math.isfinite(stats['mean_v']):
        raise ValueError("유효한 전압 표본과 평균이 필요합니다.")
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['rx_ns', 'pv_v'])
        writer.writerows(samples)


def _pose_files(folder, pan, tilt, layout):
    stem = f'pan{pan}_tilt{tilt}'
    if layout == FLAT_IMAGE_LAYOUT:
        records = folder / 'measurements'
        return folder / f'{stem}.jpg', records / f'{stem}.json', records / f'{stem}.csv'
    if layout is None:  # Original manifests used a directory per pose.
        pose = folder / stem
        return pose / 'image.jpg', pose / 'metadata.json', pose / 'voltage.csv'
    raise ValueError(f'알 수 없는 지점 저장 형식입니다. {layout}')


@dataclass(frozen=True)
class VoltagePeak:
    pan_deg: int
    tilt_deg: int
    on_v: float
    net_v: float

    @classmethod
    def from_row(cls, row):
        on_v, net_v = float(row['on_v']), float(row['net_v'])
        if not math.isfinite(on_v) or not math.isfinite(net_v):
            raise ValueError('저장 기록의 전압이 유효하지 않습니다.')
        return cls(int(row['pan_deg']), int(row['tilt_deg']), on_v, net_v)


def read_point_peak(root, point):
    """Read the first maximum mean ON voltage from a published point, including older datasets."""
    folder = Path(root) / f'point_{point:04d}'
    if not folder.is_dir():
        raise ValueError(f'지점 {point}의 완료된 수집 기록이 없습니다.')
    with (folder / 'summary.csv').open(encoding='utf-8', newline='') as stream:
        # CSV uses True/False; legacy rows have no flag and always include voltage.
        peaks = (VoltagePeak.from_row(row) for row in csv.DictReader(stream)
                 if row.get('voltage_measured') != 'False')
        peak = max(peaks, key=lambda item: item.on_v, default=None)
    if peak is None:
        raise ValueError(f'지점 {point}에 저장된 전압이 없습니다.')
    return peak


class PointWriter:
    """Publish a point by rename only after all cells were saved. Preserve failed attempts."""

    def __init__(self, root, spec, settings):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        trajectory = dict(schema_version=1, point_count=spec.point_count,
                          step_deg=spec.step_deg, period_s=spec.period_s)
        config = root / 'trajectory.json'
        try:
            _write_json(config, trajectory)
        except FileExistsError:
            if _read_json(config) != trajectory:
                raise ValueError("기존 데이터의 지점 간격·제어주기와 다릅니다. 새 데이터셋을 선택하세요.")
        self.target = root / f'point_{spec.point:04d}'
        if self.target.exists():
            raise FileExistsError(f"이미 수집한 지점입니다. 다시 수집하려면 새 데이터셋을 선택하세요. {self.target}")
        self.spec = spec
        self.path = Path(mkdtemp(prefix=self.target.name + '_partial_', dir=root))
        (self.path / 'measurements').mkdir()
        self.off_v = None
        self.saved = 0
        self.measured = 0
        self.peak = None
        self.closed = False
        _write_json(self.path / 'manifest.json', dict(storage_layout=FLAT_IMAGE_LAYOUT,
                    spec=asdict(spec), settings=settings,
                    phase_deg=spec.phase_deg, cell_count=spec.cell_count,
                    voltage_bounds=dict(zip(('pan_min', 'pan_max', 'tilt_min', 'tilt_max'),
                                            spec.voltage_bounds)),
                    voltage_cell_count=spec.voltage_cell_count))

    def baseline(self, stats, samples):
        if self.closed or self.off_v is not None:
            raise ValueError("OFF 측정을 이미 저장했거나 수집이 종료되었습니다.")
        folder = self.path / 'off'
        folder.mkdir()
        _save_voltage(folder / 'voltage.csv', stats, samples)
        _write_json(folder / 'metadata.json', stats)
        self.off_v = stats['mean_v']

    def add(self, pan, tilt, jpeg, meta, stats, samples):
        if stats is None:
            raise ValueError("ON 전압 측정값이 필요합니다.")
        return self._save_cell(pan, tilt, jpeg, meta, stats, samples)

    def add_photo(self, pan, tilt, jpeg, meta):
        self._save_cell(pan, tilt, jpeg, meta, None, None)

    def _save_cell(self, pan, tilt, jpeg, meta, stats, samples):
        pan, tilt = operator.index(pan), operator.index(tilt)
        if self.closed or self.off_v is None:
            raise ValueError("지점 수집을 시작하고 OFF 기준 전압을 먼저 저장하세요.")
        if not jpeg or not self.spec.contains(pan, tilt):
            raise ValueError("영상이 없거나 명령각이 지정한 범위 밖입니다.")
        measured = stats is not None
        if measured != self.spec.measures_voltage(pan, tilt):
            raise ValueError("해당 각도의 전압 측정 설정과 저장하려는 자료가 다릅니다.")
        image_on = self.spec.image_laser_on
        frame_light = meta.get('laser_gpio_level')
        if (not image_on or frame_light is not None) and frame_light != int(image_on):
            raise ValueError("사진의 레이저 상태가 해당 수집 모드와 다릅니다.")
        image, metadata, voltage = _pose_files(self.path, pan, tilt, FLAT_IMAGE_LAYOUT)
        with image.open('xb') as stream:  # Preserve the first capture for this pose.
            stream.write(jpeg)
        if measured:
            _save_voltage(voltage, stats, samples)
        row = dict(point=self.spec.point, phase_deg=self.spec.phase_deg,
                   pan_deg=pan, tilt_deg=tilt, off_v=self.off_v,
                   on_v=stats['mean_v'] if measured else None,
                   net_v=stats['mean_v'] - self.off_v if measured else None,
                   image=image.name, voltage_measured=measured, image_laser_on=image_on)
        _write_json(metadata, dict(row, frame=meta, voltage=stats))
        with (self.path / 'summary.csv').open('a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if self.saved == 0:
                writer.writeheader()
            writer.writerow(row)
        self.saved += 1
        if measured:
            self.measured += 1
            if self.peak is None or row['on_v'] > self.peak.on_v:
                self.peak = VoltagePeak.from_row(row)
        return row['net_v']

    def finish(self, error=''):
        if self.closed:
            return
        if error:
            _write_json(self.path / 'aborted.json', dict(error=error, saved=self.saved,
                                                       voltage_measured_count=self.measured))
        else:
            if self.saved != self.spec.cell_count:
                raise ValueError("아직 수집하지 않은 각도가 있습니다.")
            self.path.rename(self.target)
            self.path = self.target
        self.closed = True


def lookup_next(root, current_point, pan, tilt):
    """Look up absolute integer Tx commands one simulated period later, wrapping at 360°.

    Only out_of_view indicates a miss under the user-defined visibility assumption.
    Missing or incomplete data carry no observation or reward.
    """
    root = Path(root)
    pan, tilt = operator.index(pan), operator.index(tilt)
    count = _read_json(root / 'trajectory.json')['point_count']
    if not 1 <= operator.index(current_point) <= count:
        raise ValueError("현재 지점 번호가 궤적 범위 밖입니다.")
    point = current_point % count + 1
    folder = root / f'point_{point:04d}'
    target = dict(point=point, pan_deg=pan, tilt_deg=tilt)
    if not folder.is_dir():
        partial = any(root.glob(folder.name + '_partial_*'))
        return dict(target, status='incomplete_point' if partial else 'missing_point')
    manifest = _read_json(folder / 'manifest.json')
    spec = GridSpec(**manifest['spec'])
    if not spec.contains(pan, tilt):
        return dict(target, status='out_of_view')
    image, metadata, voltage = _pose_files(folder, pan, tilt, manifest.get('storage_layout'))
    measured = spec.measures_voltage(pan, tilt)
    files = (image, metadata, voltage) if measured else (image, metadata)
    if any(not file.is_file() or not file.stat().st_size for file in files):
        return dict(target, status='missing_cell')
    record = _read_json(metadata)
    # Old manifests only have fully measured cells. Off-only photos require an
    # explicit marker so missing voltage files cannot become valid observations.
    if record.get('voltage_measured', True) is not measured:
        return dict(target, status='missing_cell')
    if not measured and (record.get('image_laser_on') is not False or record.get('on_v') is not None
                         or record.get('net_v') is not None):
        return dict(target, status='missing_cell')
    return dict(record, status='ok' if measured else 'photo_only', image=str(image))
