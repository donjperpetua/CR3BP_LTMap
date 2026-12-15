import unittest
import numpy as np
from dynamics.optimal import Engine
from dynamics.cr3bp import MOON,LU
from analysis.families import propagate_member,family
from visualization.interactive import figure
class Tests(unittest.TestCase):
    def test_initial_collision(self):
        m=propagate_member(np.r_[MOON+[.001,0,0],0,0,0],np.ones(7),.1,Engine(),'time')
        self.assertEqual(m.status,'Lunar clearance violation')
        f=figure([m],None,.5)
        self.assertEqual(len(f.data),1)
    def test_inflight_collision(self):
        m=propagate_member(np.r_[MOON+[.01,0,0],-1,0,0],np.ones(7),.1,Engine(),'time',0)
        self.assertEqual(m.status,'Lunar clearance violation')
    def test_complete(self):
        ms=family(Engine(),.1,20,3,100)
        self.assertTrue(all(m.status=='Accepted' for m in ms))
        self.assertTrue(all(np.allclose(np.linalg.norm(m.d,axis=1),1) for m in ms))
        self.assertTrue(all(np.all(np.diff(m.y[6])<=1e-10) for m in ms))
        self.assertGreater(len(figure(ms,ms[0],.5).data),1)
if __name__=='__main__': unittest.main()
