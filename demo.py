"""Run a reproducible local lunar transfer, or supply your own shooting seeds."""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from dynamics.cr3bp import MOON
from dynamics.optimal import Engine,hamiltonian
from dynamics.shooting import propagate,solve
from visualization.plots import plot_comparison

def main():
    p=argparse.ArgumentParser(); p.add_argument('--acceleration',type=float,default=1e-3); p.add_argument('--isp',type=float,default=3000); p.add_argument('--output',default='comparison.png'); p.add_argument('--no-show',action='store_true'); args=p.parse_args()
    e=Engine(args.acceleration,args.isp)
    x0=np.r_[MOON+[-.045,0,.008],0.,-.48,.025]
    T=.08
    # Construct a feasible PMP extremal by backward mass-costate adjustment.
    from scipy.optimize import root_scalar
    base=np.array([.2,-.1,.1,-.8,.3,-.2,0.])
    def end(lm):
        l=base.copy(); l[-1]=lm; return propagate(x0,l,T,e,'time').y[13,-1]
    base[-1]=root_scalar(end,x0=0,x1=1).root
    s=propagate(x0,base,T,e,'time'); xf=s.y[:6,-1]
    # Normalize normal time extremal to H=0.
    h=hamiltonian(s.y[:,0],e,'time'); base/=1-h
    if 1-h<=0: raise RuntimeError('Invalid normal time seed')
    st,z=solve(x0,xf,e,'time',np.r_[base,np.log(T)])
    # Same-duration limiting case; both objectives use full thrust.
    tf=T; seed=base.copy()*10
    for rho in [0.]:
        sf,seed=solve(x0,xf,e,'fuel',seed,tf=tf,rho=rho)
    for name,s in [('Time',st),('Fuel',sf)]: print(name,'duration TU',s.t[-1],'mass used',1-s.y[6,-1],'endpoint residual',np.max(np.abs(s.y[:6,-1]-xf)))
    plot_comparison([('Minimum time',st,e,'time',0.),('Minimum fuel',sf,e,'fuel',0.)],args.output)
    if not args.no_show: plt.show()
if __name__=='__main__': main()
