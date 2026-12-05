import unittest
import numpy as np
from utils.signal import (
    InputSignals,
    broadband,
    db_to_voltage,
    isotropic_noise,
    linear,
    narrowband,
    sinusoidal,
)


class FactoryTests(unittest.TestCase):
    def test_time_varying_setup_and_psd(self):
        inputs = InputSignals(
            [narrowband(linear(1000, 10), SL=100, az=linear(0, .1)),
             broadband(500, 2000, SL=90, spectrum=lambda f: f)],
            [isotropic_noise(500, 2000, NL=sinusoidal(60, 3, 4)),
             isotropic_noise(100, 800, NL=50, dimension=2)],
            db_to_v=db_to_voltage(1e-6),
        )
        snapshot = inputs.at(1)
        self.assertEqual(snapshot.signals[0].f, 1010)
        self.assertEqual(snapshot.signals[0].az, .1)
        self.assertEqual(snapshot.signals[0].el, 0)
        self.assertEqual(snapshot.noises[0].NL, 63)
        self.assertEqual(snapshot.noises[1].dimension, 2)
        edges = [0, 500, 1000, 2000]
        for name in ('0', '1'):
            self.assertAlmostEqual(
                np.dot(inputs.psd(name, edges), np.diff(edges)),
                inputs.voltage(name, 0)**2)
        self.assertAlmostEqual(
            np.dot(inputs.noise_psd('0', edges), np.diff(edges)),
            inputs.noise_voltage('0', 0)**2)

    def test_parameter_origins_and_conversion(self):
        self.assertEqual(linear(10, 2, t0=3)(1), 6)
        self.assertAlmostEqual(sinusoidal(10, 2, 4, t0=3, phase=np.pi/2)(3), 12)
        convert = db_to_voltage(2, reference_db=40)
        self.assertEqual(convert(40), 2)
        self.assertEqual(convert(60), 20)
        inputs = InputSignals([narrowband(100, SL=60, TL=20, db_to_v=convert)],
                              db_to_v=db_to_voltage(1))
        self.assertEqual(inputs.voltage('0', 0), 2)

    def test_invalid_parameters(self):
        for build in (lambda: linear(0, np.inf), lambda: sinusoidal(0, 1, 0),
                      lambda: db_to_voltage(0), lambda: broadband(20, 10, SL=0),
                      lambda: isotropic_noise(0, 100, NL=0, dimension=4)):
            with self.assertRaises(ValueError):
                build()

    def test_uncorrelated_noise_management_and_psd(self):
        from utils.signal import UncorrNoise, uncorr_noise
        noise = uncorr_noise(10, 30, NL=linear(0, 20), spectrum=lambda f: f,
                             db_to_v=db_to_voltage(1))
        inputs = InputSignals(noises=[noise, isotropic_noise(10, 30, NL=0)],
                              db_to_v=db_to_voltage(2))
        snapshot = inputs.at(1)
        self.assertIsInstance(snapshot.noises[0], UncorrNoise)
        self.assertEqual(snapshot.noises[0].NL, 20)
        self.assertEqual(inputs.noise_voltage('0', 1), 10)
        np.testing.assert_allclose(inputs.noise_psd('0', [0, 10, 20, 30], t=1),
                                   [0, 3.75, 6.25])
        inputs.add_noise('white', uncorr_noise(10, 30, NL=0))
        np.testing.assert_allclose(inputs.noise_psd('white', [0, 10, 30, 40]),
                                   [0, .2, 0])
        self.assertIsInstance(inputs.remove_noise('white'), UncorrNoise)
