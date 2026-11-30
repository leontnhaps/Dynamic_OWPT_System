"""INA219 header-only phase fit and whole-bit decisions for a known payload width."""

import math
from bisect import bisect_left, bisect_right
from collections import deque
from itertools import accumulate, islice

from common.ook_experiment import HEADER, PAYLOAD_BITS, SYNC_WORD, THRESHOLD_BITS, TRAILING_ZEROS


HEADER_EDGES = (0, *(i for i in range(1, len(HEADER)) if HEADER[i] != HEADER[i-1]), len(HEADER))
MIN_CONTRAST_V = .024  # Six INA219 voltage counts.


def _frame_length(payload_bits):
    if type(payload_bits) is not int or payload_bits < 1:
        raise ValueError('Expected a positive payload width in bits.')
    return len(HEADER) + payload_bits + len(TRAILING_ZEROS)


def header_residual(n0, n1, y0, y1, squares, total_y):
    """Least-squares two-level fit, scalar on the Pi or vectorized in the PC analysis."""
    lo, hi = y0 / n0, y1 / n1
    sst = squares - total_y ** 2 / (n0 + n1)
    sse = squares - y0 * lo - y1 * hi
    return lo, hi, sse, sst


def bit_decisions(counts, sums, threshold):
    decisions = []
    for count, value in zip(counts, sums):
        mean = float(value / count) if count else None
        decisions.append(dict(samples=int(count), mean_v=mean,
                              decision='?' if mean is None else str(int(mean >= threshold))))
    return decisions


def fit_header(times, values, bit, lo, hi):
    """Find the best header origin within the supplied range using the speed test's SSE/SST rule."""
    offsets = [i * bit for i in HEADER_EDGES]
    # A sample can change header assignment only when it crosses a run boundary.
    cuts = {lo, hi}
    for offset in offsets:
        left, right = bisect_right(times, lo + offset), bisect_left(times, hi + offset)
        cuts.update(t - offset for t in times[left:right])
    cuts = sorted(cuts)
    centered = [v-values[0] for v in values]
    prefix = list(accumulate(centered, initial=0.0))
    squares = list(accumulate((v*v for v in centered), initial=0.0))
    scores = []
    on = [i for i, edge in enumerate(HEADER_EDGES[:-1]) if HEADER[edge] == '1']
    for left, right in zip(cuts, cuts[1:]):
        origin = (left + right) / 2
        edges = [bisect_left(times, origin + offset) for offset in offsets]
        begin, end = edges[0], edges[-1]
        n1 = sum(edges[i+1] - edges[i] for i in on)
        n0 = end - begin - n1
        score = math.inf
        if n0 and n1:
            total_y = prefix[end] - prefix[begin]
            y1 = sum(prefix[edges[i+1]] - prefix[edges[i]] for i in on)
            low, high, sse, sst = header_residual(n0, n1, total_y-y1, y1,
                                                   squares[end]-squares[begin], total_y)
            if high > low and sst > 0:
                score = max(0., sse) / sst
        scores.append(score)
    best = min(scores, default=math.inf)
    if not math.isfinite(best):
        return None
    matched = [abs(score-best) <= 1e-12 + 1e-12*abs(best) for score in scores]
    first = matched.index(True)
    end = first + 1
    while end < len(matched) and matched[end]:
        end += 1
    return (cuts[first] + cuts[end]) / 2


def decode_captured_frame(rows, bit_ms, payload_bits=PAYLOAD_BITS):
    """Read the observed angle frame after acquisition. No requested angle is an input."""
    if not math.isfinite(bit_ms) or bit_ms <= 0:
        raise ValueError('Invalid bit period.')
    frame_bits = _frame_length(payload_bits)
    result = dict(verified=False, header_verified=False, payload_bits=None,
                  tail_bits=None, origin_ms=None, reason='시작 신호 판독에 필요한 전압 표본이 부족합니다.')
    times, values = [], []
    first_ns = last_ns = None
    for ns, code in rows:
        if (type(ns) is not int or ns < 0 or (last_ns is not None and ns <= last_ns)
                or type(code) is not int or not 0 <= code <= 8191):
            raise ValueError('Rx 표본 시각 또는 전압값이 유효하지 않습니다.')
        if code == 8191:
            result['reason'] = 'INA219 전압 표본이 포화되어 각도를 확인할 수 없습니다.'
            return result
        if first_ns is None:
            first_ns = ns
        times.append((ns-first_ns) / 1e6)
        values.append(code * .004)
        last_ns = ns
    if not times:
        return result

    # Match the reference test's search interval and fit only the known header.
    limit = times[-1] - (len(HEADER) + payload_bits) * bit_ms
    if limit < 0:
        return result
    result['reason'] = 'Rx 전압에서 시작 신호를 확인하지 못했습니다.'
    if max(values) - min(values) < MIN_CONTRAST_V:
        return result
    origin = fit_header(times, values, bit_ms, 0, limit) if limit else 0
    if origin is None:
        return result
    edges = [bisect_left(times, origin + i * bit_ms) for i in range(frame_bits+1)]
    counts = [b-a for a, b in zip(edges, edges[1:])]
    if not all(counts[:len(HEADER)]):
        return result
    sums = [sum(values[a:b]) for a, b in zip(edges, edges[1:])]

    def header_level(symbol):
        cells = [i for i, bit in enumerate(HEADER) if bit == symbol]
        return sum(sums[i] for i in cells) / sum(counts[i] for i in cells)

    low, high = header_level('0'), header_level('1')
    if high-low < MIN_CONTRAST_V:
        return result
    decisions = bit_decisions(counts, sums, (low+high)/2)
    bits = ''.join(cell['decision'] for cell in decisions)
    if not bits.startswith(HEADER):
        return result
    data = bits[len(HEADER):len(HEADER)+payload_bits]
    tail = bits[len(HEADER)+payload_bits:]
    result.update(header_verified=True, origin_ms=origin, tail_bits=tail)
    if '?' in data:
        result['reason'] = f'각도 데이터 {data.index("?")+1}번째 비트에 전압 표본이 없습니다.'
        return result
    result['payload_bits'] = data
    if '?' in tail:
        result['reason'] = f'끝 신호 {tail.index("?")+1}번째 비트에 전압 표본이 없습니다.'
    elif tail != TRAILING_ZEROS:
        result['reason'] = f'끝 신호가 {tail}로 읽혔습니다 (기대값 {TRAILING_ZEROS}).'
    elif times[-1] < origin + frame_bits * bit_ms:
        result['reason'] = '끝 신호 구간이 끝나기 전에 전압 기록이 종료됐습니다.'
    else:
        result.update(verified=True, reason='')
    return result


class PayloadDecoder:
    """Stream one observed payload at a time. No expected payload enters this decoder."""

    def __init__(self, bit_ms, payload_bits=PAYLOAD_BITS):
        self.bit = bit_ms / 1000
        if not math.isfinite(self.bit) or self.bit <= 0:
            raise ValueError('Invalid bit period.')
        self.frame_bits = _frame_length(payload_bits)
        self.history = deque()
        self.next_check = -math.inf

    def feed(self, t_seconds, volts):
        if not math.isfinite(t_seconds) or not math.isfinite(volts):
            raise ValueError('Invalid INA219 time or voltage.')
        bit = self.bit
        history = self.history
        if history:
            gap = t_seconds - history[-1][0]
            if gap <= 0:
                raise ValueError('Rx timestamps must increase.')
            if gap > bit:
                history.clear()  # Do not infer bit levels across an unobserved bit.
        history.append((t_seconds, volts))
        while history[0][0] < t_seconds - (self.frame_bits+4)*bit:
            history.popleft()
        if t_seconds < self.next_check or t_seconds - history[0][0] < (self.frame_bits-1)*bit:
            return None
        self.next_check = t_seconds + bit
        # Work in a local clock to avoid precision loss at long uptimes.
        base = history[0][0]
        times = [t-base for t, _ in history]
        values = [v for _, v in history]
        around = times[-1] - self.frame_bits*bit
        lo, hi = max(0., around-2*bit), around+2*bit
        # Both sample windows lie well inside the long 0 and 1 training runs for
        # every candidate. Skip the expensive fit on idle voltage.
        def plateau(a, b):
            sample = values[bisect_left(times, around+a*bit):bisect_left(times, around+b*bit)]
            return sum(sample)/len(sample) if sample else None
        dark, bright = plateau(3, 5), plateau(12, 14)
        if dark is None or bright is None or bright-dark < MIN_CONTRAST_V/2:
            return None
        origin = fit_header(times, values, bit, lo, hi)
        if origin is None or origin + self.frame_bits*bit > times[-1]:
            return None
        edges = [bisect_left(times, origin+i*bit) for i in range(self.frame_bits+1)]
        counts = [b-a for a, b in zip(edges, edges[1:])]
        if not all(counts):
            return None
        sums = [sum(values[a:b]) for a, b in zip(edges, edges[1:])]
        def level(symbol):
            indices = [i for i, b in enumerate(HEADER) if b == symbol]
            return sum(sums[i] for i in indices) / sum(counts[i] for i in indices)
        low, high = level('0'), level('1')
        if high - low < MIN_CONTRAST_V:
            return None
        decision = bit_decisions(counts, sums, (low + high)/2)
        observed = ''.join(cell['decision'] for cell in decision)
        if not observed.startswith(HEADER) or not observed.endswith(TRAILING_ZEROS):
            return None
        # Permit a subsequent complete frame but never report overlapping fits of this one.
        self.next_check = t_seconds + 3*bit
        return observed[len(HEADER):-len(TRAILING_ZEROS)]


class BarkerStreamDecoder:
    """Calibrate levels on the training field, then align the frame using Barker-13.

    Each of four staggered grids keeps one frame. The decision threshold belongs
    to that candidate and is retained for its payload and trailer.
    """

    PHASES = 4

    def __init__(self, bit_ms, payload_bits=PAYLOAD_BITS):
        self.bit = bit_ms / 1000
        if not math.isfinite(self.bit) or self.bit <= 0:
            raise ValueError('Invalid bit period.')
        self.frame_bits = _frame_length(payload_bits)
        self.last_sample = None

    def _restart(self, t):
        self.origin = t
        self.index = 0
        self.partial = [0, 0., 0.]
        self.quarters = deque(maxlen=self.PHASES)
        self.grids = [deque(maxlen=self.frame_bits) for _ in range(self.PHASES)]
        self.best = None
        self.choose_at = 0
        self.eligible_at = 0

    def feed(self, t_seconds, volts):
        if not math.isfinite(t_seconds) or not math.isfinite(volts):
            raise ValueError('Invalid INA219 time or voltage.')
        if self.last_sample is not None and t_seconds <= self.last_sample:
            raise ValueError('Rx timestamps must increase.')
        if self.last_sample is None or t_seconds - self.last_sample > self.bit:
            self._restart(t_seconds)
        self.last_sample = t_seconds
        index = math.floor((t_seconds - self.origin) * self.PHASES / self.bit)
        payload = None
        while self.index < index:
            self.index += 1
            result = self._end_quarter()
            if result is not None:
                payload = result
        self.partial[0] += 1
        self.partial[1] += volts
        self.partial[2] += volts * volts
        return payload

    def _end_quarter(self):
        self.quarters.append(self.partial)
        self.partial = [0, 0., 0.]
        if len(self.quarters) < self.PHASES:
            return None
        grid = self.grids[self.index % self.PHASES]
        grid.append(tuple(map(sum, zip(*self.quarters))))
        if len(grid) < self.frame_bits or self.index < self.eligible_at:
            return None

        candidate = self._sync_fit(grid)
        if candidate is not None:
            score, threshold = candidate
            if self.best is None:
                self.choose_at = self.index + self.PHASES - 1
            if self.best is None or score < self.best[0]:
                self.best = (score, self.index, tuple(grid), threshold)
        if self.best is None or self.index < self.choose_at:
            return None
        _, end, symbols, threshold = self.best
        self.best = None
        data = symbols[len(HEADER):]
        if any(n == 0 for n, _, _ in data):
            return None
        bits = ''.join('1' if total >= n * threshold else '0' for n, total, _ in data)
        if bits.endswith(TRAILING_ZEROS):
            # Do not accept a second candidate whose sync starts inside this frame.
            self.eligible_at = end + (self.frame_bits - len(THRESHOLD_BITS)) * self.PHASES
            return bits[:-len(TRAILING_ZEROS)]
        return None

    @staticmethod
    def _sync_fit(grid):
        """Fit OFF/ON on the training samples and score only the Barker samples."""
        counts = [0, 0]
        totals = [0., 0.]
        for bit, (n, total, _) in zip(THRESHOLD_BITS, grid):
            if not n:
                return None
            level = int(bit)
            counts[level] += n
            totals[level] += total
        low, high = (total / n for total, n in zip(totals, counts))
        if high - low < MIN_CONTRAST_V:
            return None
        threshold = (low + high) / 2
        # A single bright interval must not stand in for the eight ON symbols.
        if any((total >= n * threshold) != (bit == '1')
               for bit, (n, total, _) in zip(THRESHOLD_BITS, grid)):
            return None
        count = 0
        voltage_sum = squares = residual = 0.
        sync = islice(grid, len(THRESHOLD_BITS), len(HEADER))
        for bit, (n, total, square) in zip(SYNC_WORD, sync):
            if not n or (total >= n * threshold) != (bit == '1'):
                return None
            expected = high if bit == '1' else low
            residual += square - 2 * expected * total + n * expected ** 2
            count += n
            voltage_sum += total
            squares += square
        variance = squares - voltage_sum ** 2 / count
        if variance <= 0:
            return None
        return max(0., residual) / variance, threshold
