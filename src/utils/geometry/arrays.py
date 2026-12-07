"""アレイ素子座標の生成。距離は m、角度は rad。

各関数は (n_channels, 3) の独立した float64 配列を返す。
配置の基底は [broadside, endfire, cross(broadside, endfire)]。
方向ベクトルは内部で正規化し、非直交の指定は拒否する。
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .array_geometry import _real_array, _scalar


def _count(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{name} must be an integer')
    if value < 1:
        raise ValueError(f'{name} must be positive')
    return int(value)


def _positive(value: float, name: str) -> float:
    value = _scalar(value, name)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def _center(value: ArrayLike) -> NDArray[np.float64]:
    value = _real_array(value, 'center')
    if value.shape != (3,):
        raise ValueError('center must have shape (3,)')
    return value


def _direction(value: ArrayLike, name: str) -> NDArray[np.float64]:
    value = _real_array(value, name)
    if value.shape != (3,):
        raise ValueError(f'{name} must have shape (3,)')
    scale = np.max(np.abs(value))
    if scale == 0:
        raise ValueError(f'{name} must be nonzero')
    value = value / scale
    return value / np.linalg.norm(value)


def _place(positions: NDArray[np.float64], center: ArrayLike,
           broadside: ArrayLike, endfire: ArrayLike) -> NDArray[np.float64]:
    b = _direction(broadside, 'broadside')
    e = _direction(endfire, 'endfire')
    if abs(float(b @ e)) > 1e-12:
        raise ValueError('broadside and endfire must be perpendicular')
    # Remove numerical roundoff only; do not silently change a requested direction.
    e = e - (b @ e) * b
    e /= np.linalg.norm(e)
    frame = np.stack((b, e, np.cross(b, e)))
    return positions @ frame + _center(center)


def linear(n_channels: int, spacing: float, *,
           center: ArrayLike = (0.0, 0.0, 0.0),
           broadside: ArrayLike = (1.0, 0.0, 0.0),
           endfire: ArrayLike = (0.0, 1.0, 0.0)) -> NDArray[np.float64]:
    """等間隔ライン。重心は center。endfire 方向へチャネルが増える。"""
    n = _count(n_channels, 'n_channels')
    spacing = _positive(spacing, 'spacing')
    positions = np.zeros((n, 3))
    positions[:, 1] = (np.arange(n) - (n - 1) / 2) * spacing
    return _place(positions, center, broadside, endfire)


def planar(nx: int, ny: int, dx: float, dy: float, *,
           center: ArrayLike = (0.0, 0.0, 0.0),
           broadside: ArrayLike = (1.0, 0.0, 0.0),
           endfire: ArrayLike = (0.0, 1.0, 0.0)) -> NDArray[np.float64]:
    """broadside を法線とする矩形格子。重心は center。

    nx/dx は endfire 方向、ny/dy は cross(broadside, endfire) 方向。
    endfire 方向のインデックスが先に増える。"""
    nx, ny = _count(nx, 'nx'), _count(ny, 'ny')
    dx, dy = _positive(dx, 'dx'), _positive(dy, 'dy')
    x, y = np.meshgrid((np.arange(nx) - (nx - 1) / 2) * dx,
                       (np.arange(ny) - (ny - 1) / 2) * dy)
    return _place(np.column_stack((np.zeros(nx * ny), x.ravel(), y.ravel())),
                  center, broadside, endfire)


def arc(n_channels: int, radius: float, angle_span: float, *,
        angle_center: float = 0.0,
        center: ArrayLike = (0.0, 0.0, 0.0),
        broadside: ArrayLike = (1.0, 0.0, 0.0),
        endfire: ArrayLike = (0.0, 1.0, 0.0)) -> NDArray[np.float64]:
    """broadside/endfire 平面の円弧（湾曲アレイ）。center は曲率中心で重心ではない。

    0 < angle_span < 2π [rad]。両端を含む等角度配置で、角度が増える順。
    1素子の場合は angle_center に配置。角度0は broadside、正は endfire 方向。
    """
    n = _count(n_channels, 'n_channels')
    radius = _positive(radius, 'radius')
    span = _positive(angle_span, 'angle_span')
    if span >= 2 * np.pi:
        raise ValueError('angle_span must be less than 2*pi; use circular for a full circle')
    middle = _scalar(angle_center, 'angle_center')
    angles = middle + (np.linspace(-span / 2, span / 2, n) if n > 1 else np.zeros(1))
    return _place(np.column_stack((radius * np.cos(angles), radius * np.sin(angles),
                                  np.zeros(n))), center, broadside, endfire)


def circular(n_channels: int, radius: float, *, start_angle: float = 0.0,
             center: ArrayLike = (0.0, 0.0, 0.0),
             broadside: ArrayLike = (1.0, 0.0, 0.0),
             endfire: ArrayLike = (0.0, 1.0, 0.0)) -> NDArray[np.float64]:
    """broadside/endfire 平面の円形。円の中心は center。終端は重複しない。

    broadside は角度0の半径方向、endfire はその接線方向を指定する配置上の基準。"""
    n = _count(n_channels, 'n_channels')
    radius = _positive(radius, 'radius')
    angles = _scalar(start_angle, 'start_angle') + np.arange(n) * (2 * np.pi / n)
    return _place(np.column_stack((radius * np.cos(angles), radius * np.sin(angles),
                                  np.zeros(n))), center, broadside, endfire)


def cylindrical(n_around: int, n_layers: int, radius: float, dz: float, *,
                start_angle: float = 0.0,
                center: ArrayLike = (0.0, 0.0, 0.0),
                broadside: ArrayLike = (1.0, 0.0, 0.0),
                endfire: ArrayLike = (0.0, 1.0, 0.0)) -> NDArray[np.float64]:
    """cross(broadside, endfire) 軸周りの円筒側面。等間隔の円形リングを積み、軸方向の中央を center に置く。

    下層から上層へ、各層では circular と同じ角度順。端面には素子を置かない。
    """
    n_around, n_layers = _count(n_around, 'n_around'), _count(n_layers, 'n_layers')
    dz = _positive(dz, 'dz')
    ring = circular(n_around, radius, start_angle=start_angle)
    positions = np.tile(ring, (n_layers, 1))
    positions[:, 2] = np.repeat((np.arange(n_layers) - (n_layers - 1) / 2) * dz, n_around)
    return _place(positions, center, broadside, endfire)


def sparse(positions: ArrayLike, indices: ArrayLike) -> NDArray[np.float64]:
    """元の配置から素子を選択。非負・重複なしの整数インデックスを指定順に採用。

    座標の再中心化は行わない。乱数による配置は呼び出し側で indices を生成する。
    """
    positions = _real_array(positions, 'positions')
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
        raise ValueError('positions must have shape (n_channels, 3) with n_channels >= 1')
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError('indices must be a nonempty one-dimensional array')
    if indices.dtype.kind not in 'iu':
        raise TypeError('indices must contain integers')
    if np.any(indices < 0) or np.any(indices >= len(positions)):
        raise ValueError('indices must be within the channel range')
    if np.unique(indices).size != indices.size:
        raise ValueError('indices must not contain duplicates')
    return positions[indices].copy()

