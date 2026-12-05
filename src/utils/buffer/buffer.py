"""任意軸の配列を一定長で切り出す、NumPy のみに依存するバッファ。"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc


class Buffer:
    """逐次入力する配列を任意軸に沿って蓄積し、固定長で返す。

    ``frame_size`` 要素を ``hop_size`` 要素間隔で切り出す。単位は配列要素数で、
    軸に時間などの意味を要求しない。hop_size の省略時は重複なし。
    窓掛け、FFT、スレッド間同期、容量制限は担当しない。

    入力はコピーして所有し、各出力も独立した配列とする。最初の空でない入力の
    dtype と対象軸以外の shape を reset/flush まで固定する。暗黙の dtype 変換は
    行わない。object を含む dtype は参照先の所有権が曖昧になるため拒否する。
    同一インスタンスを複数スレッドから同時に操作しないこと。
    """

    def __init__(self, frame_size: int, hop_size: int | None = None, axis: int = -1) -> None:
        self._frame_size = _integer(frame_size, "frame_size")
        self._hop_size = self._frame_size if hop_size is None else _integer(hop_size, "hop_size")
        self._axis = _integer(axis, "axis")
        if self._frame_size <= 0 or self._hop_size <= 0:
            raise ValueError("frame_size and hop_size must be positive")
        self.reset()

    @property
    def frame_size(self) -> int:
        """出力の対象軸の長さ（要素数）。"""
        return self._frame_size

    @property
    def hop_size(self) -> int:
        """隣接する出力の開始位置の間隔（要素数）。"""
        return self._hop_size

    @property
    def axis(self) -> int:
        """入力・出力における切り出し軸。負の軸番号も保持する。"""
        return self._axis

    @property
    def pending(self) -> int:
        """次の出力に使用する保持要素数。重複部分を含み、スキップ待ちは含まない。"""
        return 0 if self._buffer is None else self._buffer.shape[-1]

    def push(self, x: ArrayLike) -> list[NDArray[Any]]:
        """入力をコピーして蓄積し、完成した出力を開始位置順で返す。

        入力の axis 以外の shape を保ち、出力の axis 長を frame_size にする。
        不足時・空入力時は空リスト。スカラー、無効な軸、shape/dtype の変更は
        ValueError、object dtype は TypeError とし、検証失敗時は状態を変えない。
        空入力は検証するが、新しい系列の shape/dtype を確定しない。
        """
        arr = np.asarray(x)
        if not -arr.ndim <= self.axis < arr.ndim:
            raise ValueError("axis is out of bounds for input")
        if arr.dtype.hasobject:
            raise TypeError("object dtype is not supported")
        moved = np.moveaxis(arr, self.axis, -1)
        if self._buffer is not None:
            if moved.shape[:-1] != self._buffer.shape[:-1]:
                raise ValueError("Input shape mismatch except along buffer axis")
            if moved.dtype != self._buffer.dtype:
                raise ValueError("Input dtype mismatch; reset before changing dtype")
        if moved.shape[-1] == 0:
            return []

        # hop がフレーム長より大きい場合、未到着の隙間も次回入力で飛ばす。
        skipped = min(self._skip, moved.shape[-1])
        moved = moved[..., skipped:]
        combined = moved.copy() if self._buffer is None else np.concatenate((self._buffer, moved), axis=-1)
        frames: list[NDArray[Any]] = []
        start = 0
        while start + self.frame_size <= combined.shape[-1]:
            frames.append(np.moveaxis(combined[..., start:start + self.frame_size], -1, self.axis).copy())
            start += self.hop_size

        # 残余をコピーし、大きな入力配列全体を view 経由で保持し続けない。
        remainder = combined[..., start:].copy()
        self._skip = self._skip - skipped + max(0, start - combined.shape[-1])
        self._buffer = remainder
        return frames

    def process(self, x: ArrayLike) -> list[NDArray[Any]]:
        """push と同じ契約で入力を処理する（FrameBuffer からの移行用）。"""
        return self.push(x)

    def flush(self, pad: bool = True, fill_value: Any = 0) -> list[NDArray[Any]]:
        """系列を終了し、残余を最大一つの出力にしてから reset する。

        pad=True では残余を frame_size まで fill_value で埋める。重複由来の
        残余も含む。pad=False または残余なしなら空リストを返す。
        fill_value は NumPy の代入規則で保持 dtype に変換する。
        埋め込みに失敗した場合は状態を維持する。出力の軸順序は入力と同じ。
        """
        frames: list[NDArray[Any]] = []
        if pad and self._buffer is not None and self.pending:
            padded = np.full(self._buffer.shape[:-1] + (self.frame_size,), fill_value, dtype=self._buffer.dtype)
            padded[..., :self.pending] = self._buffer
            frames.append(np.moveaxis(padded, -1, self.axis).copy())
        self.reset()
        return frames

    def reset(self) -> None:
        """残余とスキップ待ちを破棄する。次回は別の shape/dtype で開始できる。"""
        self._buffer: NDArray[Any] | None = None
        self._skip = 0
