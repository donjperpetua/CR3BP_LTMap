import unittest
from types import SimpleNamespace
import numpy as np
from visualization.interactive import objective_history


class ObjectiveTests(unittest.TestCase):
    def test_histories(self):
        t = np.array([0., .5, 1.])
        y = np.ones((14, 3))
        y[6] = [1., .98, .98]
        for mode, expected in [('time', t), ('fuel', [0., .02, .02])]:
            base = SimpleNamespace(t=t, y=y, objective=mode)
            sample = SimpleNamespace(**vars(base), status='Accepted', index=0)
            rejected = SimpleNamespace(objective=mode, status='Rejected')
            chart = objective_history(base, [sample, rejected], sample)
            self.assertEqual(len(chart.data), 2)
            for trace in chart.data:
                np.testing.assert_allclose(trace.y, expected)
