"""素子座標と遠方音源の平面波に対する幾何計算。"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _real_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf':
        raise TypeError(f'{name} must contain real numbers')
    array = array.astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite')
    return array


def _scalar(value: float, name: str) -> float:
    array = _real_array(value, name)
    if array.ndim != 0:
        raise ValueError(f'{name} must be a scalar')
    return float(array)


class ArrayGeometry:
    """positions は (チャネル数, 3) の [x, y, z] 座標 [m]。

    行順がチャネル順。入力座標をコピーして保持し、自動的な中心移動はしない。
    az は +x から +y への方位角、el は xy 平面から +z への仰角 [rad]。
    角度はアレイから音源を見る方向を表す。
    """

    def __init__(self, positions: ArrayLike):
        positions = _real_array(positions, 'positions')
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            raise ValueError('positions must have shape (n_channels, 3) with n_channels >= 1')
        self._positions = positions

    @property
    def positions(self) -> NDArray[np.float64]:
        """素子座標 [m] のコピー。"""
        return self._positions.copy()

    @property
    def n_channels(self) -> int:
        return self._positions.shape[0]

    def relative_to(self, reference: ArrayLike) -> NDArray[np.float64]:
        """基準点 [x, y, z] [m] からの相対座標を新しい配列で返す。"""
        reference = _real_array(reference, 'reference')
        if reference.shape != (3,):
            raise ValueError('reference must have shape (3,)')
        return self._positions - reference

    def delays(self, az: float, el: float, speed: float, *,
               reference: ArrayLike = (0.0, 0.0, 0.0)) -> NDArray[np.float64]:
        """遠方音源の相対到達時間 [s] を (n_channels,) で返す。

        正は基準点より遅く到達することを表す。speed は正の伝搬速度 [m/s]。
        tau = -(position - reference)・direction / speed。
        az/el は有限のスカラーで指定する。近距離の球面波は扱わない。
        """
        az = _scalar(az, 'az')
        el = _scalar(el, 'el')
        speed = _scalar(speed, 'speed')
        if speed <= 0:
            raise ValueError('speed must be positive')
        direction = np.array([np.cos(el) * np.cos(az),
                              np.cos(el) * np.sin(az), np.sin(el)])
        return -(self.relative_to(reference) @ direction) / speed
