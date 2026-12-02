"""1次元の角度格子。角度の単位はすべてラジアン。

内部の格子座標は、折り返し境界をまたぐ場合も単調増加する。
補間用のパディングと虚ビームの生成・管理は、このモジュールの責務に含めない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray


_EPS = 1e-10


class GridScale(Enum):
    """角度格子の刻み方を指定する。"""

    ANGLE = "angle"
    SIN = "sin"
    COS = "cos"

    @property
    def _offset(self) -> float:
        return np.pi / 2 if self is GridScale.COS else 0.0

    def _to_coordinate(self, angle: ArrayLike) -> NDArray[np.float64]:
        """角度を単調増加する展開座標に変換する。"""
        a = np.asarray(angle, dtype=np.float64)

        if self is GridScale.ANGLE:
            return a

        # COSをSINの座標系に位相シフトし、単調な半周期ごとに
        # 幅2の連続した区間へ展開する。
        a = a + self._offset
        q = np.floor((a + np.pi / 2) / np.pi)

        return 2 * q + np.sin(a - q * np.pi)

    def _to_angle(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        """展開座標を角度に戻す。角度を一定の周期範囲に折り返さない。"""
        u = np.asarray(coordinate, dtype=np.float64)

        if self is GridScale.ANGLE:
            return u

        q = np.floor((u + 1) / 2)
        s = np.clip(u - 2 * q, -1.0, 1.0)

        return q * np.pi + np.arcsin(s) - self._offset


@dataclass(frozen=True, slots=True)
class BeamGrid:
    """等間隔の内部座標、または指定した角度配列から定義する角度格子。

    startはラジアン単位の開始角度、stepは選択したスケールでの正の刻み幅。
    SIN/COSのstepは、角度間隔ではなく展開座標上の間隔を表す。
    角度配列から作る格子はANGLEスケール、step=Noneとする。角度は折り返さない。
    """

    start: float
    step: float | None
    nbeam: int
    scale: GridScale = GridScale.ANGLE
    _u0: float = field(init=False, repr=False)
    _explicit: tuple[float, ...] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scale, GridScale):
            raise TypeError("scale must be a GridScale")

        if not isinstance(self.nbeam, (int, np.integer)) or self.nbeam < 1:
            raise ValueError("nbeam must be a positive integer")

        if not np.isfinite(self.start):
            raise ValueError("start must be finite")

        object.__setattr__(self, "_u0", float(self.scale._to_coordinate(self.start)))

        if self._explicit is None:
            if self.step is None or not np.isfinite(self.step) or self.step <= 0:
                raise ValueError("step must be positive and finite")

            if not np.isfinite(self._u0 + (self.nbeam - 1) * self.step):
                raise ValueError("grid endpoint must be finite")
        else:
            if self.scale is not GridScale.ANGLE or self.step is not None:
                raise ValueError("explicit grids require ANGLE scale and step=None")

            a = np.asarray(self._explicit, dtype=np.float64)
            if (a.shape != (self.nbeam,) or not np.all(np.isfinite(a))
                    or a[0] != self._u0 or np.any(np.diff(a) <= 0)):
                raise ValueError("invalid explicit grid")

            object.__setattr__(self, "_explicit", tuple(map(float, a)))

    @classmethod
    def from_range(
        cls,
        start: float,
        stop: float,
        nbeam: int,
        scale: GridScale = GridScale.ANGLE,
    ) -> BeamGrid:
        """折り返さずに単調増加させた角度範囲から、両端を含む格子を生成する。

        例えば±180度の境界をまたぐ場合は、170〜190度をラジアンに変換して指定する。
        全周の場合は、同じ方向を表す始点と終点の両方を含む。
        """
        if not isinstance(nbeam, (int, np.integer)) or nbeam < 2:
            raise ValueError("from_range requires at least two beams")

        if not np.isfinite(start) or not np.isfinite(stop) or start >= stop:
            raise ValueError("a finite increasing angular range is required")

        if not isinstance(scale, GridScale):
            raise TypeError("scale must be a GridScale")

        u0, u1 = scale._to_coordinate([start, stop])
        step = (u1 - u0) / (nbeam - 1)

        return cls(float(start), float(step), nbeam, scale)

    @classmethod
    def from_array(cls, angles: ArrayLike) -> BeamGrid:
        """仰角のプリセットなど、指定した角度配列からANGLE格子を生成する。"""
        a = np.asarray(angles, dtype=np.float64)

        if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
            raise ValueError("a finite, nonempty 1-D array is required")

        if np.any(np.diff(a) <= 0):
            raise ValueError("angles must be strictly increasing")

        return cls(float(a[0]), None, len(a), GridScale.ANGLE, tuple(a))

    @property
    def _coordinates(self) -> NDArray[np.float64]:
        """内部の格子座標を昇順で返す。"""
        if self._explicit is not None:
            return np.asarray(self._explicit, dtype=np.float64)

        return self._u0 + self.step * np.arange(self.nbeam)

    @property
    def angles(self) -> NDArray[np.float64]:
        return self._to_angle(self._coordinates)

    @property
    def cos(self) -> NDArray[np.float64]:
        """各格子点の角度に対する余弦を返す。"""
        return np.cos(self.angles)

    @property
    def sin(self) -> NDArray[np.float64]:
        """各格子点の角度に対する正弦を返す。"""
        return np.sin(self.angles)

    @property
    def stop(self) -> float:
        u = (self._explicit[-1] if self._explicit is not None
             else self._u0 + (self.nbeam - 1) * self.step)
        return float(self._to_angle(u))

    def _to_coordinate(self, angle: ArrayLike) -> NDArray[np.float64]:
        return self.scale._to_coordinate(angle)

    def _to_angle(self, coordinate: ArrayLike) -> NDArray[np.float64]:
        return self.scale._to_angle(coordinate)

    def index_at(self, angle: ArrayLike) -> NDArray[np.float64]:
        """小数を含むインデックスを返す。等間隔の格子では範囲外への外挿も可能。"""
        if self.step is None:
            raise ValueError("fractional index undefined for explicit grid")

        return (self._to_coordinate(angle) - self._u0) / self.step

    def angle_at(self, index: ArrayLike) -> NDArray[np.float64]:
        """インデックスを角度に変換する。角度配列から作った格子では整数を指定する。"""
        i = np.asarray(index)

        if self._explicit is not None:
            if (not np.issubdtype(i.dtype, np.integer)
                    or np.any(i < 0) or np.any(i >= self.nbeam)):
                raise ValueError("explicit grid requires in-range integer indices")

            return self._coordinates[i]

        return self._to_angle(self._u0 + i * self.step)

    def get_slice(self, start: float, stop: float) -> slice:
        """両端を含む角度区間にある既存の格子点を選択する。

        選択範囲は格子の範囲内に制限する。新しい格子点は生成しない。
        """
        if not np.isfinite(start) or not np.isfinite(stop) or start > stop:
            raise ValueError("a finite nondecreasing range is required")

        a, b = self._to_coordinate([start, stop])

        if self._explicit is not None:
            x = self._coordinates
            i = int(np.searchsorted(x, a - _EPS))
            j = int(np.searchsorted(x, b + _EPS, side="right"))
        else:
            # 丸め誤差で端点が選択から漏れないよう、微小な許容誤差を設ける。
            i = int(np.ceil((a - self._u0) / self.step - _EPS))
            j = int(np.floor((b - self._u0) / self.step + _EPS)) + 1

        i = max(0, min(self.nbeam, i))
        j = max(i, min(self.nbeam, j))

        return slice(i, j)


def main() -> None:
    """格子の生成、範囲選択、ビームフォーミングでの利用例。"""
    np.set_printoptions(precision=4, suppress=True)

    # 1. COSスケールで等間隔の全周方位角格子を作る（両端を含む）。
    az = BeamGrid.from_range(0.0, 2 * np.pi, 9, GridScale.COS)
    print("Full-circle COS grid")
    print("  step:", az.step)
    print("  cos:", az.cos)
    print("  sin:", az.sin)
    print("  angles [deg]:", np.rad2deg(az.angles))

    # 2. 元の格子を変更せずにシミュレーション範囲を選択する。
    selected = az.get_slice(*np.deg2rad([60, 240]))
    print("\nSimulation range")
    print("  slice:", selected)
    print("  angles [deg]:", np.rad2deg(az.angles[selected]))

    # 3. 角度と小数を含むインデックスを相互に変換する。
    angle = np.deg2rad(90)
    index = az.index_at(angle)
    print("\nIndex conversion")
    print("  index:", index)
    print("  restored angle [deg]:", np.rad2deg(az.angle_at(index)))

    # 4. 不等間隔の仰角プリセットを作る（刻み幅は未定義）。
    el = BeamGrid.from_array(np.deg2rad([-15, -5, 0, 5, 15]))
    print("\nElevation preset [deg]:", np.rad2deg(el.angles))

    # 5. 利用側のコードで、独立した2つの格子を組み合わせる。
    #    方向ベクトル配列の形状は（仰角数, 方位角数, 3）。
    x = el.cos[:, None] * az.cos[selected][None, :]
    y = el.cos[:, None] * az.sin[selected][None, :]
    z = np.broadcast_to(el.sin[:, None], x.shape)
    directions = np.stack((x, y, z), axis=-1)
    print("\nDirection shape:", directions.shape)

    # 6. ANGLE・SINスケールの等間隔格子も同じ公開APIで扱える。
    for scale in (GridScale.ANGLE, GridScale.SIN):
        grid = BeamGrid.from_range(-np.pi / 2, np.pi / 2, 5, scale)
        print(f"{scale.name} angles [deg]:", np.rad2deg(grid.angles))


    # 7. 利用側で両端に虚ビームを追加し、補間用のビーム列を作る。
    #    等間隔格子の範囲外インデックスを使い、元の刻み幅で延長する。
    #    from_array()の格子は刻み幅が未定義のため、この方法では延長しない。
    physical = BeamGrid.from_range(0.0, np.pi, 9, GridScale.COS)
    npad = 2  # 各端に追加する虚ビーム数。
    interpolation_indices = np.arange(-npad, physical.nbeam + npad)
    interpolation_angles = physical.angle_at(interpolation_indices)

    # 虚ビームの判定と実ビームの位置は利用側で管理する。
    virtual_mask = ((interpolation_indices < 0)
                    | (interpolation_indices >= physical.nbeam))
    physical_slice = slice(npad, npad + physical.nbeam)

    # 仰角0度の補間用方向ベクトル。虚ビームも含めて評価する場合に使う。
    interpolation_directions = np.column_stack((
        np.cos(interpolation_angles),
        np.sin(interpolation_angles),
        np.zeros(interpolation_angles.size),
    ))
    print("\n虚ビームを含む補間用ビーム列")
    print("  インデックス:", interpolation_indices)
    print("  角度 [deg]:", np.rad2deg(interpolation_angles))
    print("  虚ビームの位置:", virtual_mask)
    print("  方向ベクトルの形状:", interpolation_directions.shape)
    print("  実ビームの角度 [deg]:",
          np.rad2deg(interpolation_angles[physical_slice]))

    # ここで生成したのは補間節点の位置のみ。
    # 虚ビームに与える信号値や境界条件は、利用側の補間方式に応じて決める。


if __name__ == "__main__":
    main()
