"""Indirect collocation for initial-costate discovery; independently propagate to verify."""
import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicHermiteSpline
from .cr3bp import MU,MOON,C,LU,gravity
from .optimal import hamiltonian,control
from analysis.families import propagate_member


TERMINAL_TOL = 2e-5

def vector_rhs(y,engine,mode,rho):
    r,v,m,lr,lv=y[:3],y[3:6],np.maximum(y[6],.03),y[7:10],y[10:13]
    n=np.maximum(np.linalg.norm(lv,axis=0),1e-12); d=-lv/n
    g=r.copy();g[2]=0; hl=lv.copy();hl[2]=0
    for w,center in [(1-MU,np.array([-MU,0,0])),(MU,MOON)]:
        dr=r-center[:,None]; q=np.maximum(np.linalg.norm(dr,axis=0),.003)
        g-=w*dr/q**3;hl+=w*(3*dr*np.sum(dr*lv,axis=0)/q**5-lv/q**3)
    S=engine.B*(1-y[13])-engine.A*n/m
    u=np.ones_like(m) if mode=='time' else .5*(1-np.tanh(S/rho))
    return np.vstack((v,g+C@v+engine.A*u*d/m,-engine.B*u,-hl,-lr-C.T@lv,-engine.A*u*n/m**2))


def seed(x0,xf,T,engine,s):
    spl=CubicHermiteSpline([0,T],np.stack([x0[:3],xf[:3]]),np.stack([x0[3:],xf[3:]]),axis=0)
    r=spl(s*T).T;v=spl(s*T,1).T; a=spl(s*T,2).T
    req=a-np.column_stack([gravity(p)[0] for p in r.T])-C@v
    lv=-req/np.maximum(np.linalg.norm(req,axis=0),1e-8)/max(engine.A,.01)
    lr=-np.gradient(lv,s*T,axis=1)-C.T@lv
    y=np.vstack((r,v,1-engine.B*T*s,lr,lv,np.zeros_like(s)))
    h=hamiltonian(y[:,-1],engine,'time')-1
    if h<-.01:y[7:]*=-1/h
    return y


def solve_transfer(x0,xf,engine,mode='time',time_guess=0.6,clearance=100.,nominal=None,fuel_factor=1.15):
    s=np.linspace(0,1,100); x0=np.asarray(x0);xf=np.asarray(xf)
    def bc(a,b):return np.r_[a[:6]-x0,a[6]-1,b[:6]-xf,b[13]]
    if mode=='time':
        def fun(t,y,p):return np.exp(np.clip(p[0],-5,3))*vector_rhs(y,engine,mode,0)
        def boundary(a,b,p):return np.r_[bc(a,b),hamiltonian(b,engine,mode)]
        errors=[]
        for T in dict.fromkeys([time_guess,time_guess*.65,time_guess*1.5,time_guess*2.3]):
            try:
                sol=solve_bvp(fun,boundary,s,seed(x0,xf,T,engine,s),p=[np.log(T)],tol=2e-6,max_nodes=2500)
                if not sol.success: errors.append(sol.message);continue
                duration=float(np.exp(sol.p[0]));lam=sol.y[7:,0];rho=0.
                member=verify(x0,xf,lam,duration,engine,mode,clearance,rho)
                return member,lam,rho
            except (ValueError,RuntimeError,FloatingPointError,OverflowError) as e:errors.append(str(e))
        raise RuntimeError('Time shooting/collocation did not verify: '+'; '.join(errors))
    if nominal is None: raise ValueError('Fuel continuation requires verified time solution')
    base,_,_=nominal; T0=base.t[-1]; duration=T0*fuel_factor
    y=np.vstack([np.interp(s,base.t/T0,row) for row in base.y]); y[7:]*=engine.B/max(engine.A*np.median(np.linalg.norm(y[10:13],axis=0)),1e-12)
    # Continue duration and smoothing separately. Fixed final time, free mass.
    schedule=[(T0*(1+(fuel_factor-1)*f),engine.B*.2) for f in [.25,.5,.75,1.]]+[(duration,engine.B*k) for k in [.1,.04,.015,.005]]
    for T,rho in schedule:
        sol=solve_bvp(lambda t,z:T*vector_rhs(z,engine,'fuel',rho),bc,s,y,tol=2e-6,max_nodes=4000)
        if not sol.success:raise RuntimeError('Fuel continuation failed: '+sol.message)
        y=sol.sol(s)
    lam=sol.y[7:,0]; member=verify(x0,xf,lam,duration,engine,mode,clearance,rho)
    return member,lam,rho


def verify(x0,xf,lam,T,engine,mode,clearance,rho):
    if not 0<T<20:raise RuntimeError('Invalid duration')
    m=propagate_member(x0,lam,T,engine,mode,clearance,rho=rho)
    if m.status!='Accepted':raise RuntimeError('Nominal rejected: '+m.status)
    err=np.max(np.abs(m.y[:6,-1]-xf)); mass=abs(m.y[13,-1]); h=abs(hamiltonian(m.y[:,-1],engine,mode,rho)) if mode=='time' else 0
    if max(err,mass,h)>TERMINAL_TOL:raise RuntimeError(f'Independent IVP verification failed: state={err:.3g}, mass adjoint={mass:.3g}, H={h:.3g}')
    return m
