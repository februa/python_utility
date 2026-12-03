"""信号設定と時間変化パラメータのファクトリ。波形は生成しない。"""
from __future__ import annotations

import math

from .input_signals import (
    BandPassSpec, BroadBandSignal, IsotropicNoise, NarrowBandSignal,
    Parameter, SpectrumShape, VoltageConverter, UncorrNoise, _finite,
)


def narrowband(f: Parameter, *, SL: Parameter, az: Parameter = 0.0,
               el: Parameter = 0.0, TL: Parameter = 0.0,
               db_to_v: VoltageConverter | None = None) -> NarrowBandSignal:
    """狭帯域設定。f は Hz、az/el は rad。方向の既定値はともに 0。"""
    return NarrowBandSignal(f=f, SL=SL, az=az, el=el, TL=TL, db_to_v=db_to_v)


def broadband(f_low: Parameter, f_high: Parameter, *, SL: Parameter,
              az: Parameter = 0.0, el: Parameter = 0.0, TL: Parameter = 0.0,
              spectrum: SpectrumShape | None = None,
              db_to_v: VoltageConverter | None = None) -> BroadBandSignal:
    """広帯域設定。spectrum 省略時は帯域内で一様。"""
    return BroadBandSignal(f_low=f_low, f_high=f_high, SL=SL, az=az, el=el,
                           TL=TL, spectrum=spectrum, db_to_v=db_to_v)


def isotropic_noise(f_low: Parameter, f_high: Parameter, *, NL: Parameter,
                    dimension: int = 3, spectrum: SpectrumShape | None = None,
                    db_to_v: VoltageConverter | None = None) -> IsotropicNoise:
    """帯域付き等方性雑音。BandPassSpec を内部で作成する。"""
    return IsotropicNoise(NL=NL, bandpass=BandPassSpec(f_low=f_low, f_high=f_high),
                          dimension=dimension, spectrum=spectrum, db_to_v=db_to_v)


def uncorr_noise(f_low: Parameter, f_high: Parameter, *, NL: Parameter,
                 spectrum: SpectrumShape | None = None,
                 db_to_v: VoltageConverter | None = None) -> UncorrNoise:
    """素子間で無相関な雑音設定。NL は各素子の帯域全体のレベル。"""
    return UncorrNoise(NL=NL, bandpass=BandPassSpec(f_low=f_low, f_high=f_high),
                       spectrum=spectrum, db_to_v=db_to_v)


def linear(initial: float, rate: float, *, t0: float = 0.0) -> Parameter:
    """initial + rate * (t - t0)。rate の単位は設定値の単位/秒。

    t0 の前後とも直線で外挿する。範囲の制限や折り返しはしない。
    """
    initial = _finite(initial, "initial")
    rate = _finite(rate, "rate")
    t0 = _finite(t0, "t0")

    def value(t: float) -> float:
        return _finite(initial + rate * (_finite(t, "t") - t0), "value")

    return value


def sinusoidal(mean: float, amplitude: float, period: float, *,
               phase: float = 0.0, t0: float = 0.0) -> Parameter:
    """mean + amplitude*sin(2π*(t-t0)/period + phase)。period は秒、phase は rad。

    生成するのは設定値を評価する関数。SL/NL に使う場合は dB 上で変動する。
    """
    mean = _finite(mean, "mean")
    amplitude = _finite(amplitude, "amplitude")
    period = _finite(period, "period")
    phase = _finite(phase, "phase")
    t0 = _finite(t0, "t0")
    if period <= 0:
        raise ValueError("period must be positive")

    def value(t: float) -> float:
        return _finite(mean + amplitude * math.sin(
            2 * math.pi * (_finite(t, "t") - t0) / period + phase), "value")

    return value


def db_to_voltage(reference_v: float, *, reference_db: float = 0.0) -> VoltageConverter:
    """reference_v * 10**((dB-reference_db)/20) の RMS 電圧変換を作る。

    reference_db のレベルに対応する RMS 電圧を reference_v に指定する。
    """
    reference_v = _finite(reference_v, "reference_v")
    reference_db = _finite(reference_db, "reference_db")
    if reference_v <= 0:
        raise ValueError("reference_v must be positive")

    def convert(level_db: float) -> float:
        return _finite(reference_v * 10.0 ** (
            (_finite(level_db, "level_db") - reference_db) / 20.0), "RMS voltage")

    return convert
