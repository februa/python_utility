"""HistoryBuffer を利用する、固定 FIR のストリーミング FFT 畳み込み。"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..buffer.buffer import _integer
from ..buffer.history import HistoryBuffer


class OverlapSaveFilter:
    """一次元の因果的 FIR を各チャンネルへ独立に適用する。

    process は任意長の入力に同じ shape の出力を返す。初期履歴はゼロ。
    入力は float64 / complex128 に変換し、最初の空でない入力で
    変換後の dtype と時間軸以外の shape を固定する。変更には reset が必要。
    同一インスタンスを複数スレッドから同時に操作しないこと。
    """

    def __init__(self, coefficients: ArrayLike, *, fft_size: int | None = None,
                 axis: int = -1):
        h = np.asarray(coefficients)
        if h.dtype.kind not in 'biufc':
            raise TypeError('coefficients must be numeric')
        if h.ndim != 1 or h.size == 0 or not np.all(np.isfinite(h)):
            raise ValueError('coefficients must be a nonempty finite 1-D array')
        self._complex = np.iscomplexobj(h)
        self._coefficients = h.astype(np.complex128 if self._complex else np.float64)
        self._axis = _integer(axis, 'axis')
        if fft_size is None:
            fft_size = 1 << (2 * len(h) - 2).bit_length()
        self._fft_size = _integer(fft_size, 'fft_size')
        if self.fft_size < len(h):
            raise ValueError('fft_size must be at least the number of coefficients')
        self._history = HistoryBuffer(len(h) - 1, axis=-1)
        self._spectrum = np.fft.fft(self._coefficients, n=self.fft_size)
        self._real_spectrum = (None if self._complex else
                               np.fft.rfft(self._coefficients, n=self.fft_size))

    @property
    def coefficients(self):
        """係数のコピー。先頭が遅延ゼロの係数。"""
        return self._coefficients.copy()

    @property
    def fft_size(self) -> int:
        return self._fft_size

    @property
    def block_size(self) -> int:
        """一回の FFT で処理できる新規入力の最大長。"""
        return self.fft_size - len(self._coefficients) + 1

    @property
    def axis(self) -> int:
        return self._axis

    def reset(self) -> None:
        """入力履歴を破棄する。係数と FFT 設定は保持する。"""
        self._history.reset()

    def process(self, x: ArrayLike):
        """入力と同じ長さの因果的 FIR 出力を返し、履歴を更新する。"""
        arr = np.asarray(x)
        if arr.dtype.kind not in 'biufc':
            raise TypeError('input must be numeric')
        if not -arr.ndim <= self.axis < arr.ndim:
            raise ValueError('axis is out of bounds for input')
        if not np.all(np.isfinite(arr)):
            raise ValueError('input must be finite')
        dtype = np.complex128 if self._complex or np.iscomplexobj(arr) else np.float64
        moved = np.moveaxis(arr.astype(dtype), self.axis, -1)
        # 空入力による事前検証は履歴を変更しない。
        self._history.process(moved[..., :0])
        result = np.empty_like(moved)
        overlap = len(self._coefficients) - 1
        for start in range(0, moved.shape[-1], self.block_size):
            stop = min(start + self.block_size, moved.shape[-1])
            extended = self._history.process(moved[..., start:stop])
            if dtype is np.float64:
                spectrum = np.fft.rfft(extended, n=self.fft_size, axis=-1)
                filtered = np.fft.irfft(spectrum * self._real_spectrum,
                                       n=self.fft_size, axis=-1)
            else:
                spectrum = np.fft.fft(extended, n=self.fft_size, axis=-1)
                filtered = np.fft.ifft(spectrum * self._spectrum,
                                      n=self.fft_size, axis=-1)
            result[..., start:stop] = filtered[..., overlap:overlap + stop - start]
        return np.moveaxis(result, -1, self.axis)
