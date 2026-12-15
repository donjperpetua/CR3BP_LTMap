"""Earth–Moon rotating frame, nondimensional barycentric dynamics."""
import numpy as np
MU = 0.012150585609624
LU = 389703.2648292776e3  # m; JPL periodic-orbit API Earth–Moon system
TU = 382981.2891290545  # s
G0 = 9.80665
MOON = np.array([1-MU,0.,0.])

def gravity(r):
    a = np.array([r[0],r[1],0.]); H = np.diag([1.,1.,0.])
    for mass, center in [(1-MU, np.array([-MU,0,0])),(MU,MOON)]:
        d = r-center; s = np.linalg.norm(d)
        a -= mass*d/s**3
        H += mass*(3*np.outer(d,d)/s**5-np.eye(3)/s**3)
    return a,H

C = np.array([[0,2,0],[-2,0,0],[0,0,0]])
def rhs(t,x):
    return np.r_[x[3:6],gravity(x[:3])[0]+C@x[3:6]]

def jacobi(x):
    r=x[:3]; v=x[3:6]
    return r[0]**2+r[1]**2+2*(1-MU)/np.linalg.norm(r+[MU,0,0])+2*MU/np.linalg.norm(r-MOON)-v@v
