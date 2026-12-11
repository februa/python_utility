"""信号・雑音の設定管理。時間は秒、角度は rad、周波数は Hz。

波形生成や時刻の自動更新は行わない。変換関数の出力は RMS 電圧。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable

import numpy as np

Parameter = float | Callable[[float], float]
VoltageConverter = Callable[[float], float]
SpectrumShape = Callable[[float], float]


def _finite(value: float, name: str) -> float:
    if np.ndim(value) != 0:
        raise ValueError(f"{name} must be a scalar")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _parameter(value: Parameter, name: str) -> None:
    if not callable(value):
        _finite(value, name)


def _at(value: Parameter, t: float, name: str) -> float:
    return _finite(value(t) if callable(value) else value, name)


def _converter(value: VoltageConverter | None) -> None:
    if value is not None and not callable(value):
        raise TypeError("db_to_v must be callable or None")


@dataclass(frozen=True, kw_only=True)
class Signal:
    """SL は音源レベル、TL は伝搬損失。広帯域の SL は帯域全体。"""

    SL: Parameter
    az: Parameter
    el: Parameter
    TL: Parameter = 0.0
    db_to_v: VoltageConverter | None = None

    def __post_init__(self) -> None:
        for name in ("SL", "TL", "az", "el"):
            _parameter(getattr(self, name), name)
        _converter(self.db_to_v)

    def at(self, t: float) -> Signal:
        """時刻 t の固定値設定を返す。元の設定は変更しない。"""
        t = _finite(t, "t")
        return replace(self, **{
            name: _at(getattr(self, name), t, name)
            for name in ("SL", "TL", "az", "el")
        })


@dataclass(frozen=True, kw_only=True)
class NarrowBandSignal(Signal):
    """f(t) は瞬時周波数。"""

    f: Parameter

    def __post_init__(self) -> None:
        super().__post_init__()
        _parameter(self.f, "f")
        if not callable(self.f) and self.f < 0:
            raise ValueError("f must be nonnegative")

    def at(self, t: float) -> NarrowBandSignal:
        t = _finite(t, "t")
        return replace(super().at(t), f=_at(self.f, t, "f"))


@dataclass(frozen=True, kw_only=True)
class BroadBandSignal(Signal):
    """TL は帯域内で一様。spectrum(f) は非負の相対パワー形状。"""

    f_low: Parameter
    f_high: Parameter
    spectrum: SpectrumShape | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _band(self.f_low, self.f_high)
        _converter(self.spectrum)

    def at(self, t: float) -> BroadBandSignal:
        t = _finite(t, "t")
        return replace(super().at(t),
                       f_low=_at(self.f_low, t, "f_low"),
                       f_high=_at(self.f_high, t, "f_high"))


def _band(low: Parameter, high: Parameter) -> None:
    _parameter(low, "f_low")
    _parameter(high, "f_high")
    if not callable(low) and low < 0:
        raise ValueError("f_low must be nonnegative")
    if not callable(high) and high <= 0:
        raise ValueError("f_high must be positive")
    if not callable(low) and not callable(high) and low >= high:
        raise ValueError("f_low must be less than f_high")


@dataclass(frozen=True, kw_only=True)
class BandPassSpec:
    """通過帯域の仕様。次数・係数・フィルタ設計や適用は含まない。"""

    f_low: Parameter
    f_high: Parameter

    def __post_init__(self) -> None:
        _band(self.f_low, self.f_high)

    def at(self, t: float) -> BandPassSpec:
        t = _finite(t, "t")
        return replace(self, f_low=_at(self.f_low, t, "f_low"),
                       f_high=_at(self.f_high, t, "f_high"))


@dataclass(frozen=True, kw_only=True)
class Noise:
    """NL は bandpass 適用後の帯域全体のレベル。"""

    NL: Parameter
    bandpass: BandPassSpec
    spectrum: SpectrumShape | None = None
    db_to_v: VoltageConverter | None = None

    def __post_init__(self) -> None:
        _parameter(self.NL, "NL")
        _converter(self.spectrum)
        if not isinstance(self.bandpass, BandPassSpec):
            raise TypeError("bandpass must be a BandPassSpec")
        _converter(self.db_to_v)

    def at(self, t: float) -> Noise:
        t = _finite(t, "t")
        return replace(self, NL=_at(self.NL, t, "NL"), bandpass=self.bandpass.at(t))


@dataclass(frozen=True, kw_only=True)
class UncorrNoise(Noise):
    """素子間で全時間差にわたり無相関な雑音の設定。

    NL と spectrum は各素子に共通の単一点の特性。
    時間方向の自己相関は許容し、帯域と spectrum で決まる。
    """


@dataclass(frozen=True, kw_only=True)
class IsotropicNoise(Noise):
    """dimension=2: 水平面の全方位、3: 球面全体で一様な雑音。"""

    dimension: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, (int, np.integer)) or self.dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")


class SignalScene:
    """信号と雑音を名前付きで追加し、生成条件を組み立てる。

    個別の db_to_v が共通設定より優先。未設定では電圧評価時にエラー。
    名前は任意。リスト経由の初期登録には各リスト内で '0', '1', ... を使う。
    """

    def __init__(self, signals: Iterable[Signal] = (), noises: Iterable[Noise] = (),
                 *, db_to_v: VoltageConverter | None = None):
        _converter(db_to_v)
        self.db_to_v = db_to_v
        self._signals: dict[str, Signal] = {}
        self._noises: dict[str, Noise] = {}
        for i, signal in enumerate(signals):
            self.add(str(i), signal)
        for i, noise in enumerate(noises):
            self.add_noise(str(i), noise)

    @property
    def signals(self) -> list[Signal]:
        return list(self._signals.values())

    @property
    def noises(self) -> list[Noise]:
        return list(self._noises.values())

    def add(self, name: str, signal: Signal) -> None:
        """作成済みの信号設定を追加する。重複名はエラー。"""
        self._put(self._signals, name, signal, Signal)

    def add_noise(self, name: str, noise: Noise) -> None:
        """作成済みの雑音設定を追加する。重複名はエラー。"""
        self._put(self._noises, name, noise, Noise)

    def add_narrowband(self, name: str, f: Parameter, *, SL: Parameter,
                   az: Parameter = 0.0, el: Parameter = 0.0,
                   TL: Parameter = 0.0,
                   db_to_v: VoltageConverter | None = None) -> None:
        """狭帯域信号を名前付きで追加する。f は Hz、az/el は rad。重複名はエラー。"""
        from .signal_factories import narrowband
        self.add(name, narrowband(f, SL=SL, az=az, el=el, TL=TL, db_to_v=db_to_v))

    def add_broadband(self, name: str, f_low: Parameter, f_high: Parameter, *,
                  SL: Parameter, az: Parameter = 0.0, el: Parameter = 0.0,
                  TL: Parameter = 0.0, spectrum: SpectrumShape | None = None,
                  db_to_v: VoltageConverter | None = None) -> None:
        """広帯域信号を追加する。帯域端は Hz、SL は帯域全体。重複名はエラー。"""
        from .signal_factories import broadband
        self.add(name, broadband(f_low, f_high, SL=SL, az=az, el=el, TL=TL,
                                 spectrum=spectrum, db_to_v=db_to_v))

    def add_isotropic_noise(self, name: str, f_low: Parameter, f_high: Parameter, *,
                        NL: Parameter, dimension: int = 3,
                        spectrum: SpectrumShape | None = None,
                        db_to_v: VoltageConverter | None = None) -> None:
        """等方性雑音を追加する。dimension は 2（水平面）または 3（球面）。"""
        from .signal_factories import isotropic_noise
        self.add_noise(name, isotropic_noise(f_low, f_high, NL=NL, dimension=dimension,
                                             spectrum=spectrum, db_to_v=db_to_v))

    def add_uncorr_noise(self, name: str, f_low: Parameter, f_high: Parameter, *,
                     NL: Parameter, spectrum: SpectrumShape | None = None,
                     db_to_v: VoltageConverter | None = None) -> None:
        """素子間無相関雑音を追加する。NL は各素子の帯域全体のレベル。"""
        from .signal_factories import uncorr_noise
        self.add_noise(name, uncorr_noise(f_low, f_high, NL=NL,
                                          spectrum=spectrum, db_to_v=db_to_v))

    @staticmethod
    def _put(items, name, value, kind):
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a nonempty string")
        if not isinstance(value, kind):
            raise TypeError(f"expected {kind.__name__}")
        if name in items:
            raise ValueError(f"duplicate name: {name}")
        items[name] = value

    def get(self, name: str) -> Signal:
        return self._signals[name]

    def get_noise(self, name: str) -> Noise:
        return self._noises[name]

    def at(self, t: float) -> SignalScene:
        t = _finite(t, "t")
        result = SignalScene(db_to_v=self.db_to_v)
        for name, signal in self._signals.items():
            result.add(name, signal.at(t))
        for name, noise in self._noises.items():
            result.add_noise(name, noise.at(t))
        return result

    def voltage(self, name: str, t: float) -> float:
        signal = self.get(name).at(t)
        return self._voltage(signal.SL - signal.TL, signal.db_to_v)

    def noise_voltage(self, name: str, t: float) -> float:
        noise = self.get_noise(name).at(t)
        return self._voltage(noise.NL, noise.db_to_v)

    def _voltage(self, level: float, converter: VoltageConverter | None) -> float:
        converter = converter if converter is not None else self.db_to_v
        if converter is None:
            raise ValueError("db_to_v is not configured")
        voltage = _finite(converter(level), "RMS voltage")
        if voltage < 0:
            raise ValueError("RMS voltage must be nonnegative")
        return voltage


    def psd(self, name: str, edges, t: float = 0.0, *, quadrature: int = 64):
        """信号の片側ビン平均 PSD [V²/Hz]。edges は非負のビン境界。"""
        signal = self.get(name).at(t)
        power = self._voltage(signal.SL - signal.TL, signal.db_to_v) ** 2
        if isinstance(signal, NarrowBandSignal):
            edges = _edges(edges)
            result = np.zeros(len(edges) - 1)
            index = np.searchsorted(edges, signal.f, side="right") - 1
            if signal.f == edges[-1]:
                index = len(result) - 1
            if 0 <= index < len(result):
                result[index] = power / np.diff(edges)[index]
            return result
        if isinstance(signal, BroadBandSignal):
            return _band_psd(edges, signal.f_low, signal.f_high, signal.spectrum,
                             power, quadrature)
        raise TypeError("PSD requires NarrowBandSignal or BroadBandSignal")

    def noise_psd(self, name: str, edges, t: float = 0.0, *, quadrature: int = 64):
        """雑音の片側ビン平均 PSD。空間相関を含まない単一点の密度。"""
        noise = self.get_noise(name).at(t)
        power = self._voltage(noise.NL, noise.db_to_v) ** 2
        return _band_psd(edges, noise.bandpass.f_low, noise.bandpass.f_high,
                         noise.spectrum, power, quadrature)


def _edges(edges):
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
            or edges[0] < 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("edges must be finite, nonnegative, strictly increasing bin edges")
    return edges


def _band_psd(edges, low, high, shape, power, quadrature):
    edges = _edges(edges)
    if isinstance(quadrature, bool) or not isinstance(quadrature, (int, np.integer)) or quadrature < 2:
        raise ValueError("quadrature must be an integer >= 2")
    # 出力範囲外も含め帯域全体を積分する。部分帯域の要求を再正規化しない。
    cuts = np.unique(np.concatenate(([low, high], edges[(edges > low) & (edges < high)])))
    if shape is None:
        masses = np.diff(cuts)
    else:
        nodes, weights = np.polynomial.legendre.leggauss(quadrature)
        masses = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            frequencies = (a + b)/2 + (b-a)/2 * nodes
            values = np.array([_finite(shape(float(f)), "spectrum(f)") for f in frequencies])
            if np.any(values < 0):
                raise ValueError("spectrum(f) must be nonnegative")
            masses.append((b-a)/2 * np.dot(weights, values))
        masses = np.asarray(masses)
    total = masses.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("spectrum must have positive finite integral over the band")
    result = np.zeros(len(edges)-1)
    centers = cuts[:-1] + np.diff(cuts)/2
    indices = np.searchsorted(edges, centers, side="right")-1
    inside = (indices >= 0) & (indices < len(result))
    np.add.at(result, indices[inside], masses[inside] / total * power)
    return result / np.diff(edges)
