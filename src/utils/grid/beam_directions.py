"""方位角・仰角の格子から3次元の方向余弦を生成する。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .beam_grid import BeamGrid
from .beam_interpolation_grid import BeamInterpolationGrid


@dataclass(frozen=True, slots=True)
class BeamDirections:
    """方位角と仰角の直積に対応する単位方向ベクトル。

    各軸にBeamGridまたはBeamInterpolationGridを指定する。
    cosaz/sinazは(naz,)、cosel/sinelは(nel,)の独立した配列。
    directionsは(nel, naz, 3)で、最後の軸は(x, y, z)。
    成分は(cos(el)*cos(az), cos(el)*sin(az), sin(el))。
    az=0は+x、az=pi/2は+y、el=pi/2は+zを向く。

    補間格子では外側の点も含むクリップ後の角度を使う。
    角度の重複は除去せず、元の座標列と対応する順序・点数を保持する。
    パディング・補間座標の検証は入力格子が担当する。
    通常のBeamGridには半周期制約を課さず、全周も扱う。
    信号値やビームフォーミングの重みは生成しない。
    """

    az_grid: BeamGrid | BeamInterpolationGrid
    el_grid: BeamGrid | BeamInterpolationGrid

    def __post_init__(self) -> None:
        for name, grid in (("az_grid", self.az_grid), ("el_grid", self.el_grid)):
            if not isinstance(grid, (BeamGrid, BeamInterpolationGrid)):
                raise TypeError(f"{name} must be a BeamGrid or BeamInterpolationGrid")

    @property
    def cosaz(self) -> NDArray[np.float64]:
        return self.az_grid.cos

    @property
    def sinaz(self) -> NDArray[np.float64]:
        return self.az_grid.sin

    @property
    def cosel(self) -> NDArray[np.float64]:
        return self.el_grid.cos

    @property
    def sinel(self) -> NDArray[np.float64]:
        return self.el_grid.sin

    @property
    def directions(self) -> NDArray[np.float64]:
        """(nel, naz, 3)の方向余弦を独立した配列として返す。"""
        directions = np.empty((len(self.el_grid), len(self.az_grid), 3), dtype=np.float64)
        cosel = self.cosel[:, None]
        directions[..., 0] = cosel * self.cosaz[None, :]
        directions[..., 1] = cosel * self.sinaz[None, :]
        directions[..., 2] = self.sinel[:, None]
        return directions
