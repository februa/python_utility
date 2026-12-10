"""折り返しのない、外側の点を含むビーム補間座標。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .beam_grid import BeamGrid, GridScale


@dataclass(frozen=True, slots=True)
class BeamInterpolationGrid:
    """BeamGridの実座標を、元のビーム順で両端へ直線的に延長する。

    ANGLEは角度、SIN/COSは実際のsin/cos値を補間座標とする。
    SIN/COSの実ビームは単調な半周期内に限定する。外側の座標は
    [-1, 1]を超えてよい。角度への変換時だけこの範囲へクリップし、
    元の半周期の枝に戻す。補間座標自体は変更しない。
    from_array()の格子は刻み幅未定義のため対象外。
    外側の信号値や補間方式は利用側で決める。
    """

    grid: BeamGrid
    npad: int = 0
    _start: float = field(init=False, repr=False)
    _step: float = field(init=False, repr=False)
    _bounds: tuple[float, float] | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.grid, BeamGrid):
            raise TypeError("grid must be a BeamGrid")
        if (isinstance(self.npad, (bool, np.bool_))
                or not isinstance(self.npad, (int, np.integer)) or self.npad < 0):
            raise ValueError("npad must be a nonnegative integer")
        object.__setattr__(self, "npad", int(self.npad))
        grid = self.grid
        if grid.step is None:
            raise ValueError("interpolation requires a grid with a defined step")
        bounds = None
        step = grid.step
        if grid.scale is not GridScale.ANGLE:
            offset = 0.5 if grid.scale is GridScale.SIN else 0.0
            branch = math.floor(grid.start / np.pi + offset + 1e-12)
            if grid.stop / np.pi + offset > branch + 1 + 1e-12:
                raise ValueError("grid must lie within one monotonic half-period")
            bounds = ((branch - offset) * np.pi, (branch + 1 - offset) * np.pi)
            sign = 1 if branch % 2 == 0 else -1
            if grid.scale is GridScale.COS:
                sign = -sign
            step *= sign
        object.__setattr__(self, "_bounds", bounds)
        object.__setattr__(self, "_step", step)
        object.__setattr__(self, "_start", float(self.to_coordinate(grid.start)))

    @property
    def nbeam(self) -> int:
        """外側の点を含む補間点数。"""
        return self.grid.nbeam + 2 * self.npad

    def __len__(self) -> int:
        return self.nbeam

    @property
    def indices(self) -> NDArray[np.int64]:
        """補間座標列全体の添字（独立した配列）。"""
        return np.arange(self.nbeam, dtype=np.int64)

    def __getitem__(self, key):
        """NumPyの添字規則で補間座標を参照する。負の添字は末尾基準。"""
        return self.coordinates[key]

    def coordinate_at(self, index: ArrayLike) -> NDArray[np.float64]:
        """小数を含む添字を補間座標へ変換する。範囲外にも外挿する。"""
        indices = np.asarray(index, dtype=np.float64)
        if not np.all(np.isfinite(indices)):
            raise ValueError("index must be finite")
        return np.asarray(self._start + self._step * (indices - self.npad), dtype=np.float64)

    def index_at(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        """補間座標を小数添字へ変換する。クリップや折り返しはしない。"""
        values = np.asarray(coordinate, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("coordinate must be finite")
        return np.asarray((values - self._start) / self._step + self.npad, dtype=np.float64)

    def beam_indices(self, selection: slice | ArrayLike) -> range | NDArray[np.int64]:
        """選択から繰り返し使えるビーム番号列を返す。

        sliceはrange、1次元整数配列は独立したint64配列を返す。
        配列の順序・重複を保持し、負の番号は末尾基準で解決する。
        sliceは範囲を切り詰め、配列の範囲外番号はIndexError。
        """
        if isinstance(selection, slice):
            return range(*selection.indices(self.nbeam))
        values = np.asarray(selection)
        if values.ndim != 1:
            raise ValueError("selection must be a slice or a 1-D integer array")
        if values.size == 0:
            return np.empty(0, dtype=np.int64)
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("selection must contain integer beam indices")
        if np.any(values >= self.nbeam) or (
            np.issubdtype(values.dtype, np.signedinteger)
            and np.any(values < -self.nbeam)
        ):
            raise IndexError("beam index out of range")
        indices = values.astype(np.int64, copy=True)
        indices[indices < 0] += self.nbeam
        return indices

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """外側を含む補間座標の独立した配列。降順の場合もある。"""
        indices = np.arange(-self.npad, self.grid.nbeam + self.npad, dtype=np.float64)
        return self._start + self._step * indices

    @property
    def physical_slice(self) -> slice:
        """補間配列内で実ビームに対応する範囲。"""
        return slice(self.npad, self.npad + self.grid.nbeam)

    @property
    def angles(self) -> NDArray[np.float64]:
        """全点の角度[rad]。SIN/COSの範囲外は元の半周期の端へクリップ。

        外側の複数点が同じ角度になることがある。実ビームの角度は
        元の格子の値を保持する。返り値は独立した配列。
        """
        coordinates = self.coordinates
        if self.grid.scale is GridScale.ANGLE:
            return coordinates
        assert self._bounds is not None
        values = np.clip(coordinates, -1.0, 1.0)
        lo = self._bounds[0]
        if self.grid.scale is GridScale.COS:
            branch = round(lo / np.pi)
            principal = np.arccos(values)
            angles = (branch * np.pi + principal if branch % 2 == 0
                      else (branch + 1) * np.pi - principal)
        else:
            branch = round(lo / np.pi + 0.5)
            sign = 1 if branch % 2 == 0 else -1
            angles = branch * np.pi + sign * np.arcsin(values)
        angles[self.physical_slice] = self.grid.angles
        return angles

    @property
    def angles_valid_slice(self) -> slice:
        """クリップなしで角度に戻せる点の連続範囲。

        SIN/COSは[-1, 1]内（端点の丸め誤差1e-12を許容）、ANGLEは全点。
        実ビーム外でもこの範囲内なら含む。
        """
        if self.grid.scale is GridScale.ANGLE:
            return slice(0, self.nbeam)
        indices = np.flatnonzero(np.abs(self.coordinates) <= 1.0 + 1e-12)
        return slice(int(indices[0]), int(indices[-1]) + 1)

    @property
    def angles_valid(self) -> NDArray[np.float64]:
        """angles_valid_sliceに対応する角度配列。"""
        return self.angles[self.angles_valid_slice]

    @property
    def cos(self) -> NDArray[np.float64]:
        """クリップ後の全点の角度に対する余弦。"""
        return np.cos(self.angles)

    @property
    def sin(self) -> NDArray[np.float64]:
        """クリップ後の全点の角度に対する正弦。"""
        return np.sin(self.angles)

    def to_coordinate(self, angle: ArrayLike) -> NDArray[np.float64]:
        """評価角度を補間座標へ変換する。SIN/COSは同じ半周期内のみ。

        実ビーム範囲外でも同じ半周期内なら可。別の半周期の角度は
        折り返しによる曖昧さを避けるため拒否する。単位はrad。
        """
        angles = np.asarray(angle, dtype=np.float64)
        if not np.all(np.isfinite(angles)):
            raise ValueError("angle must be finite")
        if self._bounds is not None:
            lo, hi = self._bounds
            if np.any(angles < lo - 1e-12 * np.pi) or np.any(angles > hi + 1e-12 * np.pi):
                raise ValueError("angle must lie within the grid's monotonic half-period")
        if self.grid.scale is GridScale.SIN:
            return np.asarray(np.sin(angles), dtype=np.float64)
        if self.grid.scale is GridScale.COS:
            return np.asarray(np.cos(angles), dtype=np.float64)
        return angles.copy()
