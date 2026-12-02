"""ブロック処理で必要な過去の入力を保持する。"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .buffer import _integer


class HistoryBuffer:
    """直前の history_size 要素を今回の入力の先頭に付けて返す。

    初回の履歴はゼロ。短い入力でも過去の複数ブロックから履歴を保持する。
    最初の空でない入力で dtype と axis 以外の shape を固定し、reset で解除する。
    入力・出力・内部履歴は独立した配列。object dtype は非対応。
    同一インスタンスを複数スレッドから同時に操作しないこと。
    """

    def __init__(self, history_size: int, axis: int = -1) -> None:
        self._history_size = _integer(history_size, "history_size")
        self._axis = _integer(axis, "axis")
        if self._history_size < 0:
            raise ValueError("history_size must be nonnegative")
        self.reset()

    @property
    def history_size(self) -> int:
        return self._history_size

    @property
    def axis(self) -> int:
        return self._axis

    def process(self, x: ArrayLike) -> NDArray[Any]:
        """対象軸の長さが history_size + 入力長の配列を返し、履歴を更新する。

        空入力には履歴のみを返すが、状態は変更しない。未開始なら入力の
        shape/dtype に合わせたゼロ履歴を返す。検証失敗時も状態は変えない。
        """
        arr = np.asarray(x)
        if not -arr.ndim <= self.axis < arr.ndim:
            raise ValueError("axis is out of bounds for input")
        if arr.dtype.hasobject:
            raise TypeError("object dtype is not supported")
        moved = np.moveaxis(arr, self.axis, -1)
        history = self._history
        if history is not None:
            if moved.shape[:-1] != history.shape[:-1]:
                raise ValueError("Input shape mismatch except along history axis")
            if moved.dtype != history.dtype:
                raise ValueError("Input dtype mismatch; reset before changing dtype")
        else:
            history = np.zeros(moved.shape[:-1] + (self.history_size,), dtype=moved.dtype)
        combined = np.concatenate((history, moved), axis=-1)
        if moved.shape[-1]:
            # -0: は全体を返すため、保持長 0 は明示的に空の slice にする。
            self._history = combined[..., combined.shape[-1] - self.history_size:].copy()
        return np.moveaxis(combined, -1, self.axis)

    def reset(self) -> None:
        """履歴を破棄し、次回入力を新しい系列の先頭として扱う。"""
        self._history: NDArray[Any] | None = None
