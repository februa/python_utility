import unittest
import numpy as np
from utils.signal import (
    BandPassSpec,
    BroadBandSignal,
    SignalScene,
    IsotropicNoise,
    NarrowBandSignal,
)


class SignalSceneTests(unittest.TestCase):
    def test_direct_registration_and_generation(self):
        from utils.signal import SignalGenerator, UncorrNoise
        scene = SignalScene(db_to_v=lambda db: 10 ** (db / 20))
        scene.add_narrowband('target', lambda t: 100 + t, SL=0, TL=2, az=.1, el=.2)
        scene.add_broadband('wide', 50, 200, SL=-10, spectrum=lambda f: f)
        scene.add_isotropic_noise('ambient', 10, 300, NL=-20, dimension=2)
        scene.add_uncorr_noise('sensor', 20, 400, NL=-30, db_to_v=lambda db: 2)
        snapshot = scene.at(2)
        self.assertEqual(snapshot.get('target').f, 102)
        self.assertEqual(snapshot.get('target').TL, 2)
        self.assertEqual(snapshot.get('target').az, .1)
        self.assertEqual(snapshot.get('target').el, .2)
        self.assertEqual(snapshot.get_noise('ambient').dimension, 2)
        self.assertIsInstance(snapshot.get_noise('sensor'), UncorrNoise)
        self.assertEqual(scene.noise_voltage('sensor', 0), 2)
        samples = SignalGenerator(scene, fs=1000, seed=0).generate(64)
        self.assertEqual(samples.shape, (1, 64))
        self.assertTrue(np.isfinite(samples).all())
        with self.assertRaises(ValueError):
            scene.add_narrowband('target', 200, SL=0)
        with self.assertRaises(ValueError):
            scene.add_uncorr_noise('sensor', 20, 400, NL=0)
        with self.assertRaises(ValueError):
            scene.add_broadband('invalid', 200, 50, SL=0)
        self.assertEqual(len(scene.signals), 2)
        self.assertEqual(len(scene.noises), 2)

    def test_mixed_definitions_and_snapshot(self):
        source = NarrowBandSignal(SL=lambda t: 20+t, f=lambda t: 100+t,
                                  az=lambda t: t/10, el=0)
        broad = BroadBandSignal(SL=10, f_low=10, f_high=50, az=0, el=0)
        noise = IsotropicNoise(NL=lambda t: t, bandpass=BandPassSpec(f_low=5, f_high=50))
        inputs = SignalScene([source, broad], [noise, noise])
        snapshot = inputs.at(2)
        self.assertEqual(snapshot.signals[0].f, 102)
        self.assertEqual(snapshot.signals[0].SL, 22)
        self.assertEqual(snapshot.signals[0].az, .2)
        self.assertEqual(len(snapshot.noises), 2)
        self.assertEqual(snapshot.noises[0].NL, 2)
        self.assertTrue(callable(source.f))
        inputs.signals.clear()
        self.assertEqual(len(inputs.signals), 2)

    def test_voltage_and_override(self):
        source = NarrowBandSignal(SL=40, TL=20, f=100, az=0, el=0)
        noise = IsotropicNoise(NL=20, bandpass=BandPassSpec(f_low=1, f_high=100),
                               db_to_v=lambda db: 2*10**(db/20))
        inputs = SignalScene([source], [noise], db_to_v=lambda db: 10**(db/20))
        self.assertEqual(inputs.voltage('0', 0), 10)
        self.assertEqual(inputs.noise_voltage('0', 0), 20)
        with self.assertRaises(ValueError):
            SignalScene([source]).voltage('0', 0)

    def test_management(self):
        s = NarrowBandSignal(SL=0, f=100, az=0, el=0)
        inputs = SignalScene()
        inputs.add('target', s)
        with self.assertRaises(ValueError):
            inputs.add('target', s)
        self.assertIs(inputs.get('target'), s)
        with self.assertRaises(KeyError):
            inputs.get('missing')
        with self.assertRaises(TypeError):
            inputs.add_noise('invalid', s)

    def test_invalid_dynamic_values(self):
        band = BandPassSpec(f_low=lambda t: t, f_high=10)
        with self.assertRaises(ValueError):
            band.at(20)
        s = NarrowBandSignal(SL=0, f=lambda t: -1, az=0, el=0)
        with self.assertRaises(ValueError):
            s.at(0)
        with self.assertRaises(ValueError):
            SignalScene().at(np.nan)
        with self.assertRaises(ValueError):
            IsotropicNoise(NL=0, bandpass=band, dimension=4)

    def test_psd_power_and_shape(self):
        signal = BroadBandSignal(SL=0, az=0, el=0, f_low=10, f_high=30,
                                 spectrum=lambda f: f)
        noise = IsotropicNoise(NL=0, bandpass=BandPassSpec(f_low=10, f_high=30))
        inputs = SignalScene([signal], [noise], db_to_v=lambda db: 2)
        edges = np.array([0, 10, 20, 30, 40])
        density = inputs.psd('0', edges)
        np.testing.assert_allclose(density, [0, .15, .25, 0])
        self.assertAlmostEqual(np.dot(density, np.diff(edges)), 4)
        np.testing.assert_allclose(inputs.psd('0', [20, 30]), [.25])
        np.testing.assert_allclose(inputs.noise_psd('0', edges), [0, .2, .2, 0])

    def test_line_psd_and_dynamic_level(self):
        s = NarrowBandSignal(SL=lambda t: 20*t, f=lambda t: 10+t, az=0, el=0)
        inputs = SignalScene([s], db_to_v=lambda db: 10**(db/20))
        np.testing.assert_allclose(inputs.psd('0', [0, 10, 20], t=1), [0, 10])
        np.testing.assert_allclose(inputs.psd('0', [0, 10], t=0), [.1])
        np.testing.assert_allclose(inputs.psd('0', [20, 30]), [0])

    def test_invalid_psd(self):
        for shape in (lambda f: -1, lambda f: 0, lambda f: np.nan):
            s = BroadBandSignal(SL=0, az=0, el=0, f_low=1, f_high=10, spectrum=shape)
            with self.assertRaises(ValueError):
                SignalScene([s], db_to_v=lambda db: 1).psd('0', [0, 10])
        s = NarrowBandSignal(SL=0, f=10, az=0, el=0)
        with self.assertRaises(ValueError):
            SignalScene([s], db_to_v=lambda db: 1).psd('0', [10, 0])
