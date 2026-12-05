"""共有 FFT の混合出力を直接畳み込みと比較する。"""
import unittest
from unittest.mock import patch

import numpy as np

from utils.geometry import ArrayGeometry
from utils.signal import InputSignals, SignalGenerator, broadband, isotropic_noise
from utils.signal.signal_generator import BroadBandGenerator


class TestSharedFFT(unittest.TestCase):
    def make_generator(self, block_size=64):
        specs = InputSignals([
            broadband(100, 700, SL=-3),
            broadband(lambda t: 150 + 50*t, 900, SL=lambda t: 3*t,
                      az=lambda t: 2*t),
        ], [isotropic_noise(lambda t: 100 + 10*t, 800, NL=-6, dimension=2)],
            db_to_v=lambda db: 10**(db/20))
        return SignalGenerator(specs, 4000, seed=91,
                               array=ArrayGeometry([[0, 0, 0], [0.13, -0.07, 0.1]]),
                               speed=340, block_size=block_size, fir_taps=33,
                               noise_directions=4)

    def test_direct_convolution_reference_with_crossfade(self):
        for count in (8, 64, 512):
            actual = self.make_generator(count)
            reference = self.make_generator(count)
            previous = {}
            histories = {}
            for block_index in range(3):
                expected = np.zeros((reference.n_channels, count))
                for source_index, source in enumerate(reference._generators):
                    s = source.spec.at(block_index * count / reference.fs)
                    noise = source.noise
                    if isinstance(source, BroadBandGenerator):
                        low, high, directions = s.f_low, s.f_high, [(s.az, s.el)]
                        level = s.SL - s.TL
                    else:
                        low, high = s.bandpass.f_low, s.bandpass.f_high
                        directions, level = noise.directions, s.NL
                    # 係数設計は共通。履歴処理・畳み込み・加算は時間領域の参照実装。
                    response = noise._filters(low, high, s.spectrum, directions)
                    kernels = np.fft.irfft(response, n=reference._fft_size)[..., :reference._overlap + 1]
                    white = np.stack([rng.standard_normal(count) for rng in noise.rngs])
                    past = histories.get(source_index, np.zeros((len(directions), reference._overlap)))
                    extended = np.concatenate((past, white), axis=-1)

                    def convolve(coefficients):
                        result = np.zeros_like(expected)
                        for direction, group in enumerate(coefficients):
                            for channel, h in enumerate(group):
                                result[channel] += np.convolve(extended[direction], h)[
                                    reference._overlap:reference._overlap + count]
                        return result / np.sqrt(len(directions))

                    updated = convolve(kernels)
                    if source_index in previous:
                        old = convolve(previous[source_index])
                        weight = np.linspace(0, 1, count)
                        updated = old * (1-weight) + updated * weight
                    expected += reference._voltage(level, s.db_to_v) * updated
                    previous[source_index] = kernels
                    histories[source_index] = extended[:, -reference._overlap:]
                np.testing.assert_allclose(actual.generate(count), expected, atol=1e-13, rtol=1e-13)

    def test_transform_counts_after_filter_design(self):
        settings = InputSignals([broadband(100, 800, SL=0) for _ in range(4)],
                                [isotropic_noise(200, 900, NL=0)], db_to_v=lambda db: 1.)
        generator = SignalGenerator(settings, 4000,
                                    array=ArrayGeometry(np.zeros((16, 3)) + [0.1, 0, 0]),
                                    speed=340, noise_directions=8)
        generator.generate(256)  # フィルタ設計の変換は回数に含めない。
        with patch('numpy.fft.rfft', wraps=np.fft.rfft) as forward, \
             patch('numpy.fft.irfft', wraps=np.fft.irfft) as inverse:
            generator.generate(256)
        # 等方性雑音の8方向は1回の batched FFT 呼び出し。
        self.assertEqual(forward.call_count, 5)
        self.assertEqual(inverse.call_count, 1)
        self.assertEqual(inverse.call_args.args[0].shape[0], 16)

    def test_crossfade_uses_only_two_batched_inverse_transforms(self):
        generator = self.make_generator()
        generator.generate(64)
        # 帯域 FIR 設計にも irfft を使うので、2D（素子×周波数）の呼び出しだけ数える。
        with patch('numpy.fft.irfft', wraps=np.fft.irfft) as inverse:
            generator.generate(64)
        mixture_calls = [call for call in inverse.call_args_list if call.args[0].ndim == 2]
        self.assertEqual(len(mixture_calls), 2)


if __name__ == '__main__':
    unittest.main()
