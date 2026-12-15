import unittest
import numpy as np
from dynamics.optimal import Engine, hamiltonian
from dynamics.transfer import TERMINAL_TOL
from analysis.families import propagate_member
from visualization.constraints import diagnostics


class TerminalTests(unittest.TestCase):
    def test_terminal_conditions(self):
        engine = Engine()
        for mode in ('fuel','time'):
            m = propagate_member([.88,0,.035,0,.25,0], np.zeros(7), .01, engine, mode, rho=.001)
            target = m.y[:6,-1].copy()
            histories, row = diagnostics(m, target, engine, .001, 2.)
            self.assertAlmostEqual(histories[-1][-1], hamiltonian(m.y[:,-1], engine, mode, .001))
            self.assertEqual(row['passes'], mode=='fuel')
            self.assertAlmostEqual(row['J_aug'], row['J'] + row['norm']**2, places=4)
            target[0] += 2*TERMINAL_TOL
            _, row = diagnostics(m, target, engine, .001, 0.)
            self.assertFalse(row['passes'])
            self.assertEqual(row['J_aug'], row['J'])

