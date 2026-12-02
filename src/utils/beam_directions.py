"""方位角・仰角の格子から、虚ビームを含む方向ベクトルを生成する。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .beam_grid import BeamGrid, GridScale


def beam_directions(
    az_grid: BeamGrid,
    el_grid: BeamGrid,
    npad_az: int = 0,
) -> NDArray[np.float64]:
    """2D角度格子の単位方向ベクトルを返す。

    出力形状は ``(el_grid.nbeam, az_grid.nbeam + 2*npad_az, 3)``。
    成分は ``(cos(el)*cos(az), cos(el)*sin(az), sin(el))`` で、
    az=0 は +x、az=pi/2 は +y、el=pi/2 は +z を向く。
    角度の単位はラジアン。

    実ビームのaz範囲は、COSでは[k*pi, (k+1)*pi]、SINでは
    [-pi/2+k*pi, pi/2+k*pi]のいずれか一つに収まる必要がある
    （kは整数、両端を含む）。虚ビームの外挿はこの境界を越えてよい。

    azの各端にnpad_az個の虚ビームを、元のスケールの刻み幅で外挿する。
    実ビームは ``[:, npad_az:npad_az + az_grid.nbeam, :]`` に位置する。
    elにはパディングしない。from_array()によるazはnpad_az=0のみ対応。
    入力格子は変更せず、信号値やビームフォーミングの重みは生成しない。
    """
    if not isinstance(az_grid, BeamGrid) or not isinstance(el_grid, BeamGrid):
        raise TypeError("az_grid and el_grid must be BeamGrid instances")
    if (isinstance(npad_az, (bool, np.bool_))
            or not isinstance(npad_az, (int, np.integer)) or npad_az < 0):
        raise ValueError("npad_az must be a nonnegative integer")
    npad_az = int(npad_az)
    if npad_az and az_grid.step is None:
        raise ValueError("az padding requires a grid with a defined step")

    if az_grid.scale in (GridScale.COS, GridScale.SIN):
        # 折り返し点を整数に正規化。端点の浮動小数点誤差のみ許容する。
        offset = 0.5 if az_grid.scale is GridScale.SIN else 0.0
        start = az_grid.start / np.pi + offset
        stop = az_grid.stop / np.pi + offset
        tolerance = 1e-12
        branch = np.floor(start + tolerance)
        if stop > branch + 1 + tolerance:
            raise ValueError(
                "az grid must lie within one monotonic half-period "
                "of its SIN/COS scale"
            )

    az = az_grid.angle_at(np.arange(-npad_az, az_grid.nbeam + npad_az))
    el = el_grid.angles
    directions = np.empty((el_grid.nbeam, az.size, 3), dtype=np.float64)
    directions[..., 0] = np.cos(el)[:, None] * np.cos(az)[None, :]
    directions[..., 1] = np.cos(el)[:, None] * np.sin(az)[None, :]
    directions[..., 2] = np.sin(el)[:, None]
    return directions
