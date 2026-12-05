"""状態を保持する信号生成。公開窓口は SignalGenerator。"""
from __future__ import annotations

import numpy as np

from ..geometry.array_geometry import ArrayGeometry
from ..buffer.buffer import _integer
from .input_signals import (InputSignals, NarrowBandSignal, BroadBandSignal,
                            IsotropicNoise, UncorrNoise, _finite, _band_psd)
from ..buffer.history import HistoryBuffer


def _positive_int(value, name):
    value = _integer(value, name)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def _directions(count, dimension):
    i = np.arange(count)
    if dimension == 2:
        return np.column_stack((2 * np.pi * i / count, np.zeros(count)))
    # 球面上の等面積 Fibonacci 配置（有限方向による近似）。
    return np.column_stack((i * np.pi * (3 - np.sqrt(5)),
                            np.arcsin(1 - 2 * (i + 0.5) / count)))


def _band_kernel(low, high, spectrum, fs, taps):
    if high > fs / 2:
        raise ValueError('band must lie within [0, fs/2]')
    n = 1 << (8 * taps - 1).bit_length()
    frequencies = np.fft.rfftfreq(n, 1 / fs)
    edges = np.concatenate(([0.], (frequencies[:-1] + frequencies[1:]) / 2, [fs / 2]))
    psd = _band_psd(edges, low, high, spectrum, 1., 32)
    impulse = np.fft.fftshift(np.fft.irfft(np.sqrt(psd), n=n))
    half = taps // 2
    h = impulse[n // 2 - half:n // 2 + half + 1] * np.hanning(taps)
    energy = np.linalg.norm(h)
    if not np.isfinite(energy) or energy == 0:
        raise ValueError('band cannot be represented with these fir_taps')
    return h / energy


class NarrowBandGenerator:
    """内部生成器。周波数を台形積分し、位相を継続する。"""

    def __init__(self, spec, owner):
        self.spec, self.owner = spec, owner
        self.phase = 0.

    def generate(self, start, count):
        o = self.owner
        # すべて評価してから位相を進める。
        snapshots = [self.spec.at((start + i) / o.fs) for i in range(count + 1)]
        if any(not 0 < s.f < o.fs / 2 for s in snapshots):
            raise ValueError('narrowband frequency must satisfy 0 < f < fs/2')
        amplitudes = [o._voltage(s.SL - s.TL, s.db_to_v) for s in snapshots[:-1]]
        y = np.empty((o.n_channels, count))
        phase = self.phase
        for i, (s, amplitude) in enumerate(zip(snapshots, amplitudes)):
            tau = o._array.delays(s.az, s.el, o._speed)
            y[:, i] = np.sqrt(2) * amplitude * np.cos(phase - 2 * np.pi * s.f * tau)
            phase = (phase + np.pi * (s.f + snapshots[i + 1].f) / o.fs) % (2 * np.pi)
        self.phase = phase
        return y


class _FilteredNoise:
    """方向ごとの白色系列を FFT し、混合用の素子別スペクトルを返す。"""

    def __init__(self, owner, seed, directions):
        self.owner = owner
        self.directions = directions
        self.rngs = [np.random.default_rng(s) for s in seed.spawn(len(directions))]
        self.filters = None
        self.key = None
        self.history_size = owner._fir_taps - 1 + 2 * owner._delay_half
        self.history = HistoryBuffer(self.history_size)

    def _filters(self, low, high, spectrum, directions):
        o = self.owner
        h = _band_kernel(low, high, spectrum, o.fs, o._fir_taps)
        center = o._delay_half
        indices = np.arange(2 * center + 1)
        filters = []
        for az, el in directions:
            group = []
            for delay in o._array.delays(az, el, o._speed) * o.fs:
                # 16 サンプル半幅の窓付き sinc。共通遅延を加えて因果化する。
                delta = indices - center - delay
                window = np.where(np.abs(delta) <= 16, 0.5 + 0.5 * np.cos(np.pi * delta / 16), 0.)
                kernel = np.convolve(h, np.sinc(delta) * window)
                kernel /= np.linalg.norm(kernel)
                group.append(kernel)
            filters.append(group)
        return np.fft.rfft(np.asarray(filters), n=o._fft_size, axis=-1)

    @staticmethod
    def _apply(filters, spectrum):
        # 入力 FFT は方向ごとに一度。方向×素子×周波数の積の一時配列を作らない。
        return np.einsum('dcf,df->cf', filters, spectrum) / np.sqrt(len(filters))

    def generate(self, count, low, high, spectrum, directions):
        key = (low, high, tuple(map(tuple, directions)))
        changed = self.key != key
        new_filters = None
        if changed:
            new_filters = self._filters(low, high, spectrum, directions)
        white = np.stack([rng.standard_normal(count) for rng in self.rngs])
        extended = self.history.process(white)
        transformed = np.fft.rfft(extended, n=self.owner._fft_size, axis=-1)
        delta = None
        if self.filters is None:
            base = self._apply(new_filters, transformed)
        else:
            base = self._apply(self.filters, transformed)
            if changed:
                delta = self._apply(new_filters, transformed) - base
        if changed:
            self.filters, self.key = new_filters, key
        # 時間領域の共通クロスフェード重みは、全音源を加算した後に適用する。
        return base, delta



class BroadBandGenerator:
    """内部生成器。帯域整形と方向投影を合成した FIR を保持する。"""

    def __init__(self, spec, owner, seed):
        self.spec, self.owner = spec, owner
        self.noise = _FilteredNoise(owner, seed, [(0., 0.)])

    def generate(self, start, count):
        o = self.owner
        s = self.spec.at(start / o.fs)
        amplitude = o._voltage(s.SL - s.TL, s.db_to_v)
        base, delta = self.noise.generate(count, s.f_low, s.f_high, s.spectrum,
                                          [(s.az, s.el)])
        return amplitude * base, None if delta is None else amplitude * delta


class IsotropicNoiseGenerator:
    """内部生成器。等面積の複数方向から独立雑音を投影する。"""

    def __init__(self, spec, owner, seed):
        self.spec, self.owner = spec, owner
        directions = (_directions(owner._noise_directions, spec.dimension)
                      if np.any(owner._array.positions) else np.array([[0., 0.]]))
        self.noise = _FilteredNoise(owner, seed, directions)

    def generate(self, start, count):
        o = self.owner
        s = self.spec.at(start / o.fs)
        amplitude = o._voltage(s.NL, s.db_to_v)
        base, delta = self.noise.generate(count, s.bandpass.f_low, s.bandpass.f_high,
                                          s.spectrum, self.noise.directions)
        return amplitude * base, None if delta is None else amplitude * delta


class _UncorrelatedFilteredNoise(_FilteredNoise):
    """チャネルごとの独立入力に共通 FIR を適用。空間投影は行わない。"""

    def __init__(self, owner, seed):
        super().__init__(owner, seed, [(0., 0.)] * owner.n_channels)

    def _filters(self, low, high, spectrum, directions):
        o = self.owner
        kernel = _band_kernel(low, high, spectrum, o.fs, o._fir_taps)
        return np.fft.rfft(kernel, n=o._fft_size)

    @staticmethod
    def _apply(filters, spectrum):
        # チャネル間で加算・正規化しない。応答は1本だけを保持する。
        return spectrum * filters


class UncorrNoiseGenerator:
    """内部生成器。各素子に独立した帯域雑音を生成する。"""

    def __init__(self, spec, owner, seed):
        self.spec, self.owner = spec, owner
        self.noise = _UncorrelatedFilteredNoise(owner, seed)

    def generate(self, start, count):
        o = self.owner
        s = self.spec.at(start / o.fs)
        amplitude = o._voltage(s.NL, s.db_to_v)
        base, delta = self.noise.generate(count, s.bandpass.f_low, s.bandpass.f_high,
                                          s.spectrum, self.noise.directions)
        return amplitude * base, None if delta is None else amplitude * delta


class SignalGenerator:
    """InputSignals の設定から実数波形 (channels, samples) を連続生成する。

    設定一覧と共通変換器は構築時に取得する。生成開始時刻は 0 秒。
    内部固定ブロックによって、generate の分割位置によらない系列を生成する。
    詳しい近似と時間評価の規約は README を参照。
    """

    def __init__(self, inputs: InputSignals, fs: float, *, array: ArrayGeometry | None = None,
                 speed: float | None = None, seed: int | None = None,
                 block_size: int = 256, fir_taps: int = 129, noise_directions: int = 32):
        if not isinstance(inputs, InputSignals):
            raise TypeError('inputs must be InputSignals')
        self._fs = _finite(fs, 'fs')
        if self.fs <= 0:
            raise ValueError('fs must be positive')
        if array is not None and not isinstance(array, ArrayGeometry):
            raise TypeError('array must be ArrayGeometry or None')
        if array is not None and speed is None:
            raise ValueError('speed is required when array is specified')
        self._speed = _finite(1. if speed is None else speed, 'speed')
        if self._speed <= 0:
            raise ValueError('speed must be positive')
        self._array = ArrayGeometry([[0., 0., 0.]] if array is None else array.positions)
        self._block_size = _positive_int(block_size, 'block_size')
        if self._block_size < 2:
            raise ValueError('block_size must be at least 2')
        self._fir_taps = _positive_int(fir_taps, 'fir_taps')
        if self._fir_taps < 3 or self._fir_taps % 2 == 0:
            raise ValueError('fir_taps must be odd and at least 3')
        self._noise_directions = _positive_int(noise_directions, 'noise_directions')
        self._delay_half = int(np.ceil(np.linalg.norm(self._array.positions, axis=1).max()
                                       * self.fs / self._speed)) + 16
        self._overlap = self._fir_taps - 1 + 2 * self._delay_half
        self._fft_size = 1 << (self._block_size + self._overlap - 1).bit_length()
        self._signals, self._noises = inputs.signals, inputs.noises
        if any(type(s) not in (NarrowBandSignal, BroadBandSignal) for s in self._signals):
            raise TypeError('signals require NarrowBandSignal or BroadBandSignal')
        if any(type(s) not in (IsotropicNoise, UncorrNoise) for s in self._noises):
            raise TypeError('noises require IsotropicNoise or UncorrNoise')
        self._levels = InputSignals(db_to_v=inputs.db_to_v)
        for s in self._signals + self._noises:
            if s.db_to_v is None and inputs.db_to_v is None:
                raise ValueError('db_to_v is not configured')
        if seed is not None:
            seed = _integer(seed, 'seed')
            if seed < 0:
                raise ValueError('seed must be nonnegative')
        self._entropy = np.random.SeedSequence(seed).entropy
        self.reset()

    @property
    def fs(self):
        return self._fs

    @property
    def n_channels(self):
        return self._array.n_channels

    @property
    def time(self):
        """次に返すサンプルの時刻 [s]。先読みした内部時刻ではない。"""
        return self._returned / self.fs

    def _voltage(self, level, converter):
        return self._levels._voltage(level, converter)

    def reset(self):
        """時刻・位相・履歴・乱数を初期化し、同じ系列を再現する。"""
        specs = self._signals + self._noises
        seeds = np.random.SeedSequence(self._entropy).spawn(len(specs))
        self._generators = []
        for s, seed in zip(specs, seeds):
            if type(s) is NarrowBandSignal:
                g = NarrowBandGenerator(s, self)
            elif type(s) is BroadBandSignal:
                g = BroadBandGenerator(s, self, seed)
            elif type(s) is UncorrNoise:
                g = UncorrNoiseGenerator(s, self, seed)
            else:
                g = IsotropicNoiseGenerator(s, self, seed)
            self._generators.append(g)
        self._returned = self._generated = 0
        self._pending = np.empty((self.n_channels, 0))
        self._failed = False

    def generate(self, n_samples: int):
        """n_samples 点を返す。0 は状態を変更しない。失敗後は reset が必要。"""
        n_samples = _integer(n_samples, 'n_samples')
        if n_samples < 0:
            raise ValueError('n_samples must be nonnegative')
        if self._failed:
            raise RuntimeError('generation failed; call reset() before retrying')
        result = np.empty((self.n_channels, n_samples))
        offset = 0
        try:
            while offset < n_samples:
                if self._pending.shape[1] == 0:
                    block = np.zeros((self.n_channels, self._block_size))
                    total = delta_total = None
                    for g in self._generators:
                        if isinstance(g, NarrowBandGenerator):
                            block += g.generate(self._generated, self._block_size)
                            continue
                        base, delta = g.generate(self._generated, self._block_size)
                        if total is None:
                            total = base
                        else:
                            total += base
                        if delta is not None:
                            if delta_total is None:
                                delta_total = delta
                            else:
                                delta_total += delta
                    valid = slice(self._overlap, self._overlap + self._block_size)
                    if total is not None:
                        block += np.fft.irfft(total, n=self._fft_size, axis=-1)[:, valid]
                    if delta_total is not None:
                        difference = np.fft.irfft(delta_total, n=self._fft_size, axis=-1)[:, valid]
                        block += difference * np.linspace(0., 1., self._block_size)
                    if not np.all(np.isfinite(block)):
                        raise ValueError('generated samples must be finite')
                    self._pending = block
                    self._generated += self._block_size
                count = min(n_samples - offset, self._pending.shape[1])
                result[:, offset:offset + count] = self._pending[:, :count]
                self._pending = self._pending[:, count:]
                offset += count
        except Exception:
            self._failed = True
            raise
        self._returned += n_samples
        return result
