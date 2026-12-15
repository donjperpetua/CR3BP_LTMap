from .optimal import rhs as _rhs

def rhs(t,y,engine,rho=0.): return _rhs(t,y,engine,'fuel',rho)
