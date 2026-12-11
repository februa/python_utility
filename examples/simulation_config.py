"""初期化パラメータから信号処理用 utility を組み立てる例。

リポジトリのルートで python -m examples.simulation_config を実行する。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from utils.geometry import ArrayGeometry, arrays
from utils.grid import BeamDirections, BeamGrid, FrequencyGrid
from utils.signal import SignalGenerator, SignalScene, db_to_voltage


class SimulationConfig:
    """直線アレイで狭帯域信号と無相関雑音を生成する統合設定例。

    周波数は Hz、長さは m、速度は m/s、角度は rad。
    signal_level / noise_level は reference_v 基準の dB（雑音は帯域全体）。
    各パラメータの検証は対応する utility に委ねる。

    generator は生成位置を保持する。条件を変更する場合はこのクラスを
    作り直す。scene の後編集は構築済み generator に反映されない。
    """

    def __init__(
        self,
        *,
        fs: float = 8000.0,
        dF: float = 10.0,
        overlap: float = 0.5,
        n_channels: int = 8,
        spacing: float = 0.05,
        broadside: ArrayLike = (1.0, 0.0, 0.0),
        endfire: ArrayLike = (0.0, 1.0, 0.0),
        speed: float = 343.0,
        az_start: float = -math.pi / 2,
        az_stop: float = math.pi / 2,
        n_az: int = 181,
        elevation: float = 0.0,
        signal_frequency: float = 1000.0,
        signal_level: float = 0.0,
        signal_az: float = 0.0,
        signal_el: float = 0.0,
        noise_level: float = -20.0,
        noise_low: float = 100.0,
        noise_high: float = 3000.0,
        reference_v: float = 1.0,
        seed: int | None = 0,
        block_size: int = 256,
        fir_taps: int = 129,
    ) -> None:
        self.frequency_grid = FrequencyGrid(fs=fs, dF=dF, overlap=overlap)
        self.array = ArrayGeometry(arrays.linear(
            n_channels, spacing, broadside=broadside, endfire=endfire,
        ))
        self.az_grid = BeamGrid.from_range(az_start, az_stop, n_az)
        self.el_grid = BeamGrid(start=elevation, step=1.0, nbeam=1)
        self.beam_directions = BeamDirections(self.az_grid, self.el_grid)

        self.scene = SignalScene(db_to_v=db_to_voltage(reference_v))
        self.scene.add_narrowband(
            "target", signal_frequency, SL=signal_level, az=signal_az, el=signal_el,
        )
        self.scene.add_uncorr_noise(
            "background", noise_low, noise_high, NL=noise_level,
        )
        self.generator = SignalGenerator(
            self.scene, self.frequency_grid.fs, array=self.array, speed=speed,
            seed=seed, block_size=block_size, fir_taps=fir_taps,
        )
        # rfft 出力の処理対象。何度でも反復できる整数配列として保持する。
        self.bin_indices = self.frequency_grid.signal_bins(self.scene)


def main() -> None:
    config = SimulationConfig(n_channels=4, signal_az=math.radians(20))
    samples = config.generator.generate(config.frequency_grid.nfft)
    spectrum = np.fft.rfft(samples, axis=-1)
    selected = spectrum[..., config.bin_indices]
    print(f"samples: {samples.shape}")
    print(f"beam directions: {config.beam_directions.directions.shape}")
    print(f"selected frequencies [Hz]: {config.frequency_grid[config.bin_indices]}")
    print(f"selected spectrum: {selected.shape}")


if __name__ == "__main__":
    main()
