from .optimal import rhs as _rhs

def rhs(t,y,engine): return _rhs(t,y,engine,'time')
