"""0 Hz から fs Hz までの周波数格子とビン選択。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class FrequencyGrid:
    """fs 端点を含む格子。fs/dF は整数でなければならない。

    nfft は FFT 長、nbin は端点を含む格子点数（nfft+1）。
    fs のビンは FFT の DC と同じ周期位置なので、FFT 配列には
    full_slice を使う。周波数の単位は Hz。
    """

    fs: float
    dF: float
    overlap: float = 0.0
    _nfft: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        fs, df = float(self.fs), float(self.dF)
        if not math.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be positive and finite")
        if not math.isfinite(df) or df <= 0:
            raise ValueError("dF must be positive and finite")
        if isinstance(self.overlap, (bool, np.bool_)) or np.ndim(self.overlap) != 0:
            raise ValueError("overlap must be a finite scalar in [0, 1)")
        overlap = float(self.overlap)
        if not math.isfinite(overlap) or not 0 <= overlap < 1:
            raise ValueError("overlap must be a finite scalar in [0, 1)")
        ratio = fs / df
        if not math.isfinite(ratio):
            raise ValueError("fs/dF must be a finite integer")
        nfft = round(ratio)
        if nfft < 1 or not math.isclose(ratio, nfft, rel_tol=0, abs_tol=1e-9):
            raise ValueError("fs/dF must be a positive integer")
        object.__setattr__(self, "fs", fs)
        object.__setattr__(self, "dF", fs / nfft)
        object.__setattr__(self, "_nfft", nfft)
        object.__setattr__(self, "overlap", overlap)

    @property
    def nfft(self) -> int:
        return self._nfft

    @property
    def hop_size(self) -> int:
        """nfft * (1-overlap) を四捨五入したサンプル数（最小1）。

        overlap は指定値を保持する。整数化により実際の重複率
        1-hop_size/nfft が指定値と異なる場合がある。
        """
        return max(1, math.floor(self.nfft * (1 - self.overlap) + 0.5))

    @property
    def nbin(self) -> int:
        return self.nfft + 1

    @property
    def nbin_full(self) -> int:
        """full のビン数（fs 端点を除く）。"""
        return self.nfft

    @property
    def nbin_half(self) -> int:
        """half のビン数。偶数 FFT 長ではナイキストビンを含む。"""
        return self.nfft // 2 + 1

    @property
    def indices(self) -> NDArray[np.int64]:
        """全ビンのインデックス（独立した配列）。"""
        return np.arange(self.nbin, dtype=np.int64)

    @property
    def frequencies(self) -> NDArray[np.float64]:
        """0 と fs の両端を含む周波数（独立した配列）。"""
        return np.linspace(0, self.fs, self.nbin)

    def __getitem__(self, key):
        """ビンの添字で周波数を取得する。NumPy の配列アクセスに従う。"""
        return self.frequencies[key]

    def __len__(self) -> int:
        """fs 端点を含むビン数。"""
        return self.nbin

    @property
    def full_slice(self) -> slice:
        """0 <= f < fs。通常の FFT 配列と同じ nfft 点。"""
        return slice(0, self.nfft)

    @property
    def half_slice(self) -> slice:
        """0 <= f <= fs/2。奇数 FFT 長では fs/2 未満まで。"""
        return slice(0, self.nfft // 2 + 1)

    @property
    def fft_slice(self) -> slice:
        """互換 API。full_slice と同じ。"""
        return self.full_slice

    @property
    def full(self) -> NDArray[np.float64]:
        """0 <= f < fs の周波数配列 [Hz]。nfft 点。"""
        return self[self.full_slice]

    @property
    def half(self) -> NDArray[np.float64]:
        """0 <= f <= fs/2 の周波数配列 [Hz]。rfft の周波数軸。"""
        return self[self.half_slice]

    def nearest_index(self, frequency: float) -> int:
        """最近傍ビン。同距離なら高周波側、範囲外なら端点を返す。"""
        frequency = float(frequency)
        if not math.isfinite(frequency):
            raise ValueError("frequency must be finite")
        frequency = min(self.fs, max(0.0, frequency))
        return min(self.nfft, int(math.floor(frequency / self.dF + 0.5)))

    def nearest_slice(self, frequency: float) -> slice:
        """互換 API。get_slice(frequency, n=0) と同じ。"""
        return self.get_slice(frequency, n=0)

    def around_slice(self, frequency: float, n: int) -> slice:
        """互換 API。get_slice(frequency, n=n) と同じ。"""
        return self.get_slice(frequency, n=n)

    def get_slice(
        self, start: ArrayLike, stop: float | None = None, *, n: int | None = None,
    ) -> slice | NDArray[np.int64]:
        """周波数または区間から、配列の添字として使える選択を返す。

        get_slice(f, n=0): 最近傍と左右各 n ビンの slice（省略時 n=0）。
        get_slice([f1, f2, ...], n=0): 各近傍の和集合を昇順・重複なしの
        整数配列で返す。空配列も可。入力は1次元に限定する。
        get_slice(start, stop): 両端を含む区間内のビンの slice。
        stop と n の同時指定、および配列と stop の同時指定は不可。

        最近傍は同距離なら高周波側、範囲外なら端点。周囲は端で切り詰める。
        区間指定では端点を最近傍に丸めず、該当ビンがなければ空になる。
        区間端点の浮動小数点誤差はビン座標の 1e-10 まで許容する。
        配列指定は NumPy の advanced indexing となり、選択結果はコピー。
        """
        values = np.asarray(start, dtype=np.float64)
        if values.ndim > 1 or not np.all(np.isfinite(values)):
            raise ValueError("start must be a finite scalar or 1-D array")
        if stop is None:
            n = 0 if n is None else n
            if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
                raise ValueError("n must be a nonnegative integer")
            n = int(n)

            def neighborhood(frequency: float) -> slice:
                i = self.nearest_index(frequency)
                return slice(max(0, i - n), min(self.nbin, i + n + 1))

            if values.ndim == 0:
                return neighborhood(float(values))
            # 先に区間を併合して、重複するビンの配列生成を避ける。
            intervals = sorted((s.start, s.stop) for s in map(neighborhood, values))
            merged = []
            for lo, hi in intervals:
                if merged and lo <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                else:
                    merged.append((lo, hi))
            if not merged:
                return np.empty(0, dtype=np.int64)
            return np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in merged])
        if n is not None or values.ndim != 0:
            raise ValueError("stop requires scalar start and cannot be combined with n")
        start, stop = float(start), float(stop)
        if not math.isfinite(start) or not math.isfinite(stop) or start > stop:
            raise ValueError("a finite nondecreasing range is required")
        if stop < 0:
            return slice(0, 0)
        if start > self.fs:
            return slice(self.nbin, self.nbin)
        i = math.ceil(max(0.0, start) / self.dF - 1e-10)
        j = math.floor(min(self.fs, stop) / self.dF + 1e-10) + 1
        i = min(self.nbin, max(0, i))
        return slice(i, min(self.nbin, max(i, j)))

    def signal_bins(self, signals, *, t: float = 0.0, n: int = 0,
                    domain: str = "half") -> NDArray[np.int64]:
        """信号設定から処理ビンを昇順・重複なしで返す。

        signals は単一信号、信号 iterable、または InputSignals。
        狭帯域は最近傍と左右 n ビン、広帯域は帯域内ビンと左右 n ビン。
        広帯域内にビンがなければ選択しない。雑音は対象外。
        domain='half' は rfft、'full' は FFT の添字範囲。
        範囲外の周波数は端へ丸めず無視し、折り返しや負周波数側の追加はしない。
        """
        from ..signal.input_signals import (
            InputSignals, Signal, NarrowBandSignal, BroadBandSignal, _finite,
        )

        t = _finite(t, "t")
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        n = int(n)
        if domain not in ("half", "full"):
            raise ValueError("domain must be 'half' or 'full'")
        count = self.nbin_half if domain == "half" else self.nbin_full
        if isinstance(signals, InputSignals):
            signals = signals.signals
        elif isinstance(signals, Signal):
            signals = [signals]
        intervals = []
        for signal in signals:
            if not isinstance(signal, (NarrowBandSignal, BroadBandSignal)):
                raise TypeError("signals must contain NarrowBandSignal or BroadBandSignal")
            signal = signal.at(t)
            if isinstance(signal, NarrowBandSignal):
                if (domain == "half" and signal.f > self.fs / 2) or signal.f >= self.fs:
                    continue
                i = min(count - 1, self.nearest_index(signal.f))
                lo, hi = i, i + 1
            else:
                selected = self.get_slice(signal.f_low, signal.f_high)
                lo, hi = selected.start, min(count, selected.stop)
                if lo >= hi:
                    continue
            intervals.append((max(0, lo - n), min(count, hi + n)))
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        if not merged:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in merged])


    def bin_indices(self, selection: slice | ArrayLike, *,
                  domain: str = "half") -> range | NDArray[np.int64]:
        """slice または1次元整数配列から再利用可能なビン番号列を返す。

        half は rfft、full は FFT の添字範囲。slice は Python の規則で
        範囲を切り詰め、逆順も許容する。配列は順序・重複を保持し、範囲外は
        IndexError。負の添字は選択 domain の末尾から数える。
        slice は range、配列は独立した int64 配列を返す。
        どちらも繰り返し反復できる。入力検証は呼び出し時に行う。
        """
        if domain not in ("half", "full"):
            raise ValueError("domain must be 'half' or 'full'")
        count = self.nbin_half if domain == "half" else self.nbin_full
        if isinstance(selection, slice):
            return range(*selection.indices(count))
        values = np.asarray(selection)
        if values.ndim != 1:
            raise ValueError("selection must be a slice or a 1-D integer array")
        # [] は NumPy で float dtype になるが空選択として許容する。
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("selection must contain integer bin indices")
        if np.any(values >= count) or (np.issubdtype(values.dtype, np.signedinteger)
                                       and np.any(values < -count)):
            raise IndexError("bin index out of range for selected domain")
        indices = values.astype(np.int64, copy=True)
        indices[indices < 0] += count
        return indices
