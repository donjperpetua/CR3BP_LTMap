"""Fixed endpoint state, free final mass. Time: free duration; fuel: fixed duration."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .optimal import rhs,hamiltonian
from .cr3bp import MOON,LU

def propagate(x0,lam,tf,engine,objective,rho=0.,samples=None):
    def impact(t,y): return np.linalg.norm(y[:3]-MOON)-1737100/LU
    impact.terminal=True; impact.direction=-1
    def dry(t,y): return y[6]-.05
    dry.terminal=True; dry.direction=-1
    return solve_ivp(lambda t,y:rhs(t,y,engine,objective,rho),(0,tf),np.r_[x0,1.,lam],rtol=2e-10,atol=2e-12,method='DOP853',max_step=.025,t_eval=samples,events=[impact,dry])

def solve(x0,xf,engine,objective,guess,tf=None,rho=0.,max_nfev=300):
    free=objective=='time'
    def unpack(z): return z[:7],np.exp(z[7]) if free else tf
    def residual(z):
        lam,T=unpack(z)
        try:
            sol=propagate(x0,lam,T,engine,objective,rho)
            if not sol.success or sol.t[-1]<T-1e-9: return np.full(8 if free else 7,1e2)
            y=sol.y[:,-1]; e=np.r_[y[:6]-xf,y[13]]
            return np.r_[e,hamiltonian(y,engine,objective,rho)] if free else e
        except (ValueError,FloatingPointError): return np.full(8 if free else 7,1e2)
    bounds=(-np.inf,np.inf) if not free else (np.r_[np.full(7,-np.inf),np.log(.001)],np.r_[np.full(7,np.inf),np.log(20.)])
    fit=least_squares(residual,guess,bounds=bounds,max_nfev=max_nfev,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    lam,T=unpack(fit.x); err=np.linalg.norm(residual(fit.x),np.inf)
    if err>1e-7: raise RuntimeError(f'Shooting failed: residual {err:.3e}; try continuation or another seed')
    sol=propagate(x0,lam,T,engine,objective,rho,np.linspace(0,T,700))
    if not sol.success or len(sol.t)!=700: raise RuntimeError('Final propagation incomplete')
    return sol,fit.x
