"""Collision-screened initial-costate families; not terminal-constrained optima."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from dynamics.cr3bp import MU, MOON, LU
from dynamics.optimal import rhs, control

@dataclass
class Member:
    objective: str
    index: int
    angle: float
    status: str
    t: np.ndarray
    y: np.ndarray
    d: np.ndarray
    throttle: np.ndarray
    altitude: float

def propagate_member(x0, lam, duration, engine, objective, altitude=100., index=0, angle=0., rho=.0015):
    centers = [MOON, np.array([-MU,0.,0.])]
    radii = [(1737.1+altitude)*1000/LU, 6378.137e3/LU]
    def event(center, radius):
        def crossing(t,y): return np.linalg.norm(y[:3]-center)-radius
        crossing.terminal=True; crossing.direction=-1
        return crossing
    def dry(t,y): return y[6]-.05
    dry.terminal=True; dry.direction=-1
    events=[event(c,r) for c,r in zip(centers,radii)]+[dry]
    initial=np.r_[x0,1.,lam]
    names=['Lunar clearance violation','Earth impact','Mass floor']
    status='Accepted'
    if any(e(0,initial)<=0 for e in events):
        status=next(n for n,e in zip(names,events) if e(0,initial)<=0)
        t=np.array([0.]); y=initial[:,None]
    else:
        try:
            sol=solve_ivp(lambda t,y:rhs(t,y,engine,objective,rho),(0,duration),initial,method='DOP853',rtol=1e-9,atol=1e-11,max_step=.005,events=events,dense_output=True)
            status=next((n for n,e in zip(names,sol.t_events) if len(e)), 'Accepted' if sol.success and sol.t[-1]>=duration-1e-10 else 'Numerical failure')
            t=np.linspace(0,sol.t[-1],401); y=sol.sol(t)
            # Secondary check on dense interpolant; grazing events may evade sign-change detection.
            check=sol.sol(np.unique(np.r_[sol.t, np.linspace(0,sol.t[-1],2001)]))[:3].T
            for c,rad,n in zip(centers,radii,names):
                if np.min(np.linalg.norm(check-c,axis=1))<=rad and status=='Accepted': status=n
        except (ValueError, FloatingPointError, RuntimeError):
            status='Numerical failure'; t=np.array([0.]); y=initial[:,None]
    u,d,_=zip(*(control(v,engine,objective,rho) for v in y.T))
    return Member(objective,index,angle,status,t,y,np.array(d),np.array(u),float(np.min(np.linalg.norm(y[:3].T-MOON,axis=1))*LU/1000-1737.1))

def family(engine,duration,spread,count,altitude,modes=('time','fuel'),lm=-3.,x0=(.88,0,.035,0,.25,0)):
    out=[]
    for mode in modes:
        for i,angle in enumerate(np.linspace(-spread,spread,count)):
            a=np.deg2rad(angle); lam=np.array([.3,-.1,.15,np.cos(a),np.sin(a),.35,lm])
            out.append(propagate_member(x0,lam,duration,engine,mode,altitude,i,float(angle)))
    return out


def perturb_nominal(x0,nominal,engine,count,percent,clearance,seed=42,kind='Line'):
    base,lam,rho=nominal
    rng=np.random.default_rng(seed); scale=np.linalg.norm(lam)/np.sqrt(7)
    directions=rng.normal(size=(count,7))
    if kind=='Line':
        direction=directions[0]/np.linalg.norm(directions[0]); offsets=np.linspace(-1,1,count) if count>1 else np.array([0.]); directions=offsets[:,None]*direction*np.sqrt(7)
    else: offsets=np.arange(count)
    return [propagate_member(x0,lam+percent/100*scale*d,base.t[-1],engine,base.objective,clearance,index=i,angle=float(offsets[i]),rho=rho) for i,d in enumerate(directions)]
