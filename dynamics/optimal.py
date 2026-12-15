from dataclasses import dataclass
import numpy as np
from .cr3bp import gravity,C,LU,TU,G0

@dataclass(frozen=True)
class Engine:
    acceleration: float = 1e-3 # initial T/m, m/s²
    isp: float = 3000.
    @property
    def A(self): return self.acceleration*TU**2/LU
    @property
    def B(self): return self.acceleration*TU/(self.isp*G0)

def control(y,engine,objective,rho=0.):
    m=y[6]; lv=y[10:13]; lm=y[13]; n=np.linalg.norm(lv)
    d=-lv/max(n,1e-15)
    S=engine.B*(1-lm)-engine.A*n/m
    if objective=='time': u=1.
    elif objective=='fuel': u=0.5*(1-np.tanh(S/rho)) if rho>0 else float(S<0)
    else: raise ValueError('objective must be time or fuel')
    return u,d,S

def rhs(t,y,engine,objective,rho=0.):
    r,v,m,lr,lv=y[:3],y[3:6],y[6],y[7:10],y[10:13]
    a,H=gravity(r); u,d,_=control(y,engine,objective,rho)
    return np.r_[v,a+C@v+engine.A*u*d/m,-engine.B*u,-H.T@lv,-lr-C.T@lv,-engine.A*u*np.linalg.norm(lv)/m**2]

def hamiltonian(y,engine,objective,rho=0.):
    f=rhs(0,y,engine,objective,rho); u,_,_=control(y,engine,objective,rho)
    return (1. if objective=='time' else engine.B*u)+y[7:]@f[:7]
