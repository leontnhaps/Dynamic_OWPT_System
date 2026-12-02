"""One fresh INA219 window per settled grid pose, using the shared Rx SSH stream."""
from statistics import fmean, stdev
from uuid import uuid4

from common.angle_demo import (EXPECTED_SAMPLES, MAX_VOLTAGE_GAP_NS, MIN_VOLTAGE_SAMPLES,
                               VOLTAGE_SAMPLE_MS)


class GridVoltage:
    """The tab routes SSH events here; only the receiver clock defines the window."""

    def __init__(self, rx, duration_s):
        if not 0.1 <= duration_s <= 10:
            raise ValueError('전압 측정 시간은 0.1~10초로 입력하세요.')
        self.duration_ns = round(duration_s * 1_000_000_000)
        self.rx = rx
        self.token = 'grid-v-' + uuid4().hex
        self.phase = 'starting'
        self.samples = []
        self.seq_changes = {}
        self.last_seq = -1
        self.max_gap = 0
        rx.send(f'raw {VOLTAGE_SAMPLE_MS}', self.token)

    def accept(self, event):
        if self.phase == 'done' or event.get('token') != self.token:
            return None
        kind = event['kind']
        if self.phase == 'starting' and kind == 'started':
            if event['interval_ms'] != VOLTAGE_SAMPLE_MS:
                raise ValueError('Rx 전압 표본 간격이 요청과 다릅니다.')
            self.phase = 'sampling'
        elif self.phase == 'sampling' and kind == 'sample':
            self._sample(event)
        elif self.phase == 'stopping' and kind == 'sample':
            pass  # Already outside the window; in flight before stop reached the Pi.
        elif self.phase == 'stopping' and kind == 'stopped':
            self.phase = 'done'
            return self._result()
        else:
            raise ValueError('Rx 전압 측정 오류 · ' + str(event.get('message') or kind))
        return None

    def _sample(self, event):
        t, seq = event['rx_monotonic_ns'], event['seq']
        if self.samples:
            last_t = self.samples[-1][0]
            if t <= last_t or seq <= self.last_seq:
                raise ValueError('Rx 전압 표본 순번 또는 시각이 역전됐습니다.')
            self.max_gap = max(self.max_gap, min(t, self.end_ns) - last_t)
            if t >= self.end_ns:
                self.rx.send('stop', self.token)
                self.phase = 'stopping'
                return
        else:
            self.end_ns = t + self.duration_ns
        if event['bus_raw'] == 8191:
            raise ValueError('INA219 전압이 포화됐습니다.')
        # Preserve original sequence numbers compactly, including skipped sampler ticks.
        if not self.samples or seq != self.last_seq + 1:
            self.seq_changes[len(self.samples)] = seq
        self.last_seq = seq
        self.samples.append((t, event['bus_raw'] * 0.004))

    def _result(self):
        n = len(self.samples)
        expected = self.duration_ns / (VOLTAGE_SAMPLE_MS * 1_000_000)
        if n < expected * MIN_VOLTAGE_SAMPLES / EXPECTED_SAMPLES or self.max_gap > MAX_VOLTAGE_GAP_NS:
            raise ValueError(f'Rx 전압 표본 부족 · {n}/{expected:g}개, 최대 간격 {self.max_gap / 1e6:.1f} ms')
        volts = [v for _, v in self.samples]
        stats = dict(n=n, mean_v=fmean(volts), sd_v=stdev(volts), token=self.token,
                     window_start_ns=self.samples[0][0], window_end_ns=self.end_ns,
                     interval_ms=VOLTAGE_SAMPLE_MS, max_gap_ns=self.max_gap,
                     seq_changes=self.seq_changes)
        return stats, self.samples

    def cancel(self):
        if self.phase in ('starting', 'sampling'):
            self.rx.send('stop', self.token)
        self.phase = 'done'
