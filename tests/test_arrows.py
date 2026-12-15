import unittest
from types import SimpleNamespace

import numpy as np

from dynamics.cr3bp import LU, MOON
from visualization.interactive import figure


class ArrowTests(unittest.TestCase):
    def test_arrow_scale_and_coasting(self):
        points = np.zeros((51, 3))
        points[:, 0] = np.linspace(10000, 50000, 51)
        m = SimpleNamespace(status='Accepted', objective='time', index=0,
                            y=(MOON + points * 1000 / LU).T,
                            throttle=np.ones(51), d=np.tile([0., 2., 0.], (51, 1)))
        m.throttle[25] = 0
        for members, nominal in [([m], []), ([], [m])]:
            f = figure(members, m, .5, nominals=nominal)
            arrows, = [t for t in f.data if t.name == 'Thrust']
            self.assertEqual(arrows.type, 'scatter3d')
            np.testing.assert_allclose(arrows.x[::6], [10000, 50000])
            np.testing.assert_allclose(arrows.y[1::6], [2000, 2000])
