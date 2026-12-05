"""波形・統計・空間相関と、分割位置に依存しない生成を検証。"""
import unittest

import numpy as np

from utils.geometry import ArrayGeometry
from utils.signal import (
    InputSignals,
    SignalGenerator,
    Signal,
    Noise,
    BandPassSpec,
    narrowband,
    broadband,
    isotropic_noise,
)


def inputs(signals=(), noises=()):
    return InputSignals(signals, noises, db_to_v=lambda db: 10 ** (db / 20))


class TestSignalGenerator(unittest.TestCase):
    def test_tone_chirp_phase_and_array_sign(self):
        fs = 8000
        array = ArrayGeometry([[0, 0, 0], [0.1, 0, 0]])
        spec = narrowband(lambda t: 400 + 100 * t, SL=0)
        g = SignalGenerator(inputs([spec]), fs, array=array, speed=1000)
        y = np.concatenate([g.generate(17), g.generate(1983)], axis=1)
        t = np.arange(2000) / fs
        phase = 2 * np.pi * (400 * t + 50 * t**2)
        expected = np.sqrt(2) * np.cos(phase[None, :] +
                                     2 * np.pi * (400 + 100 * t)[None, :] *
                                     np.array([[0], [0.0001]]))
        np.testing.assert_allclose(y, expected, atol=2e-12)
        self.assertEqual(g.time, 0.25)

    def test_partition_reset_and_seed(self):
        settings = inputs([narrowband(120, SL=-10),
                           broadband(lambda t: 100 + 10*t, 800, SL=0,
                                     az=lambda t: t)],
                          [isotropic_noise(200, 900, NL=-10, dimension=2)])
        kwargs = dict(array=ArrayGeometry([[0, 0, 0], [0.1, 0, 0]]),
                      speed=340, seed=42, fir_taps=33, noise_directions=6, block_size=64)
        g = SignalGenerator(settings, 4000, **kwargs)
        expected = g.generate(501)
        g.reset()
        self.assertEqual(g.generate(0).shape, (2, 0))
        actual = np.concatenate([g.generate(n) for n in [1, 63, 2, 200, 235]], axis=1)
        np.testing.assert_array_equal(actual, expected)
        other = SignalGenerator(settings, 4000, **{**kwargs, 'seed': 43})
        self.assertFalse(np.array_equal(other.generate(501), expected))

    def test_broadband_integer_delay(self):
        fs, speed = 4000, 1000
        array = ArrayGeometry([[0, 0, 0], [-3 * speed / fs, 0, 0]])
        g = SignalGenerator(inputs([broadband(200, 900, SL=0)]), fs,
                            array=array, speed=speed, seed=8)
        y = g.generate(2048)
        np.testing.assert_allclose(y[1, 3:], y[0, :-3], atol=2e-14)

    def test_band_power_and_spectrum(self):
        fs = 4000
        g = SignalGenerator(inputs([broadband(400, 800, SL=0,
                                              spectrum=lambda f: 1 if f < 600 else 4)]),
                            fs, seed=9, fir_taps=257, block_size=1024)
        y = g.generate(66560)[0, 1024:]
        self.assertAlmostEqual(np.mean(y*y), 1, delta=0.08)
        power = np.abs(np.fft.rfft(y))**2
        f = np.fft.rfftfreq(y.size, 1/fs)
        self.assertGreater(power[(f > 350) & (f < 850)].sum() / power.sum(), 0.99)
        ratio = power[(f > 620) & (f < 780)].sum() / power[(f > 420) & (f < 580)].sum()
        self.assertAlmostEqual(ratio, 4, delta=0.65)

    def test_isotropic_spatial_correlation(self):
        # 3D 等方場の狭い帯域では相関 ≈ sinc(2*f*d/c)。
        fs, speed, distance = 4000, 1000, 0.5
        array = ArrayGeometry([[0, 0, 0], [distance, 0, 0]])
        g = SignalGenerator(inputs(noises=[isotropic_noise(450, 550, NL=0)]), fs,
                            array=array, speed=speed, seed=20, fir_taps=129,
                            block_size=1024, noise_directions=48)
        y = g.generate(33792)[:, 1024:]
        np.testing.assert_allclose(np.mean(y*y, axis=1), 1, atol=0.12)
        self.assertAlmostEqual(np.corrcoef(y)[0, 1], np.sinc(2*500*distance/speed), delta=0.1)

    def test_single_point_levels_and_silent_input(self):
        g = SignalGenerator(inputs([narrowband(100, SL=20, TL=20)]), 1000)
        self.assertEqual(g.generate(0).shape, (1, 0))
        self.assertAlmostEqual(np.mean(g.generate(1000)**2), 1, places=12)
        g = SignalGenerator(InputSignals(), 1000, array=ArrayGeometry([[1, 0, 0]]), speed=340)
        np.testing.assert_array_equal(g.generate(13), np.zeros((1, 13)))
        g = SignalGenerator(inputs(noises=[isotropic_noise(100, 300, NL=0)]), 1000, seed=1)
        self.assertEqual(g.generate(17).shape, (1, 17))

    def test_validation_and_failed_state(self):
        for kwargs in ({'fs': 0}, {'fs': np.inf}, {'fs': 1000, 'fir_taps': 4},
                       {'fs': 1000, 'noise_directions': 0}, {'fs': 1000, 'block_size': 1},
                       {'fs': 1000, 'array': ArrayGeometry([[0, 0, 0]])}):
            with self.assertRaises(ValueError):
                SignalGenerator(inputs(), **kwargs)
        for settings in (InputSignals([narrowband(100, SL=0)]),
                         inputs([Signal(SL=0, az=0, el=0)]),
                         inputs(noises=[Noise(NL=0, bandpass=BandPassSpec(f_low=10, f_high=20))])):
            with self.assertRaises((ValueError, TypeError)):
                SignalGenerator(settings, 1000)
        for spec in (narrowband(500, SL=0), broadband(100, 600, SL=0),
                     broadband(100, 200, SL=0, spectrum=lambda f: -1)):
            g = SignalGenerator(inputs([spec]), 1000)
            with self.assertRaises(ValueError):
                g.generate(1)
            with self.assertRaises(RuntimeError):
                g.generate(1)
            self.assertEqual(g.time, 0)
        g = SignalGenerator(inputs(), 1000)
        for size in (-1, True, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                g.generate(size)
        self.assertEqual(g.generate(1).shape, (1, 1))


if __name__ == '__main__':
    unittest.main()
