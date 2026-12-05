"""素子ごとの独立性、レベル、連続生成と共有 FFT を検証。"""
import unittest
from unittest.mock import patch

import numpy as np

from utils.geometry import ArrayGeometry
from utils.signal import InputSignals, SignalGenerator, uncorr_noise, isotropic_noise, broadband
from utils.signal.signal_generator import _band_kernel


class TestUncorrNoiseGeneration(unittest.TestCase):
    def make(self, noise=None, positions=None, **kwargs):
        settings = InputSignals(noises=[noise if noise is not None else
                                       uncorr_noise(300, 900, NL=0)],
                               db_to_v=lambda db: 10**(db/20))
        if positions is not None:
            kwargs.update(array=ArrayGeometry(positions), speed=340)
        return SignalGenerator(settings, fs=4000, seed=42, **kwargs)

    def test_power_crosscorrelation_and_band(self):
        g = self.make(positions=np.zeros((4, 3)))
        x = g.generate(66560)[:, 1024:]
        np.testing.assert_allclose(np.mean(x*x, axis=1), 1, atol=0.07)
        for lag in (-100, -5, 0, 5, 100):
            a, b = (x[:, -lag:], x[:, :lag]) if lag < 0 else (
                (x[:, :-lag], x[:, lag:]) if lag else (x, x))
            correlation = a @ b.T / a.shape[1]
            self.assertLess(np.max(np.abs(correlation[~np.eye(4, dtype=bool)])), 0.045)
        self.assertAlmostEqual(np.mean(x.mean(axis=0)**2), 0.25, delta=0.02)
        power = np.abs(np.fft.rfft(x))**2
        freq = np.fft.rfftfreq(x.shape[1], 1/4000)
        self.assertGreater(power[:, (freq > 250) & (freq < 950)].sum()/power.sum(), 0.99)

    def test_partition_reset_geometry_and_single_point(self):
        noise = uncorr_noise(lambda t: 200+100*t, 1000, NL=lambda t: t,
                             spectrum=lambda f: f)
        g = self.make(noise, np.zeros((3, 3)), block_size=64)
        expected = g.generate(513)
        g.reset()
        actual = np.concatenate([g.generate(n) for n in (0, 1, 63, 3, 446)], axis=1)
        np.testing.assert_array_equal(actual, expected)
        shifted = self.make(noise, [[1, 2, 3], [0, -2, 0], [3, 0, 0]], block_size=64)
        np.testing.assert_allclose(shifted.generate(513), expected, atol=2e-14)
        single = self.make(noise, block_size=64)
        np.testing.assert_allclose(single.generate(513)[0], expected[0], atol=2e-14)

    def test_dynamic_direct_convolution_and_converter(self):
        noise = uncorr_noise(lambda t: 200+100*t, 1000, NL=lambda t: t,
                             spectrum=lambda f: f, db_to_v=lambda db: 2.)
        g = self.make(noise, np.zeros((2, 3)), block_size=32, fir_taps=33)
        seeds = np.random.SeedSequence(42).spawn(1)[0].spawn(2)
        rngs = [np.random.default_rng(seed) for seed in seeds]
        past = np.zeros((2, 32))
        old = None
        for i in range(4):
            s = noise.at(i*32/4000)
            h = _band_kernel(s.bandpass.f_low, s.bandpass.f_high, s.spectrum, 4000, 33)
            extended = np.concatenate((past, np.stack([rng.standard_normal(32) for rng in rngs])), axis=1)
            updated = np.stack([np.convolve(x, h, 'valid') for x in extended])
            if old is not None:
                previous = np.stack([np.convolve(x, old, 'valid') for x in extended])
                w = np.linspace(0, 1, 32)
                updated = previous*(1-w) + updated*w
            np.testing.assert_allclose(g.generate(32), 2*updated, atol=2e-14)
            past, old = extended[:, -32:], h

    def test_mixed_sources_share_inverse_fft(self):
        settings = InputSignals([broadband(200, 1000, SL=0)],
                                [uncorr_noise(100, 900, NL=0), isotropic_noise(200, 900, NL=0)],
                                db_to_v=lambda db: 1.)
        g = SignalGenerator(settings, 4000, array=ArrayGeometry([[0, 0, 0], [0.1, 0, 0]]),
                            speed=340, seed=3)
        g.generate(256)
        with patch('numpy.fft.irfft', wraps=np.fft.irfft) as inverse:
            y = g.generate(256)
        self.assertEqual(inverse.call_count, 1)
        self.assertTrue(np.all(np.isfinite(y)))


if __name__ == '__main__':
    unittest.main()
