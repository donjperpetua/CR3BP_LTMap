"""JPL catalog access. No fabricated fallback states."""
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import numpy as np
from scipy.integrate import solve_ivp
from .cr3bp import MU, LU, TU, rhs, jacobi


def load_halo(libr, target=3.1):
    p=Path(__file__).resolve().parents[1]/'data'/f'jpl_L{libr}S.json'
    url='https://ssd-api.jpl.nasa.gov/periodic_orbits.api?'+urlencode(dict(sys='earth-moon',family='halo',libr=libr,branch='S',jacobimin=3,jacobimax=3.2))
    if p.exists(): payload=json.loads(p.read_text())
    else:
        with urlopen(url,timeout=45) as response: payload=json.load(response)
    if payload.get('signature',{}).get('version')!='1.0' or payload.get('branch')!='S' or str(payload.get('libration_point'))!=str(libr) or payload.get('family')!='halo': raise ValueError('Unexpected JPL catalog response')
    sys=payload['system']; np.testing.assert_allclose([float(sys['mass_ratio']),float(sys['lunit'])*1000,float(sys['tunit'])],[MU,LU,TU],rtol=1e-10)
    rows=[dict(zip(payload['fields'],map(float,row))) for row in payload['data']]; rows=[r for r in rows if 3<r['jacobi']<3.2]
    if not rows: raise ValueError('No catalog rows within strict Jacobi range')
    row=min(rows,key=lambda r:abs(r['jacobi']-target)); x=np.array([row[k] for k in ('x','y','z','vx','vy','vz')]); T=row['period']
    if abs(jacobi(x)-row['jacobi'])>1e-8: raise ValueError('Catalog Jacobi mismatch')
    sol=solve_ivp(rhs,(0,T),x,method='DOP853',rtol=2e-12,atol=2e-14,max_step=.01,dense_output=True)
    if not sol.success or np.linalg.norm(sol.y[:,-1]-x,np.inf)>1e-5: raise ValueError('Catalog orbit closure check failed')
    p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(payload))
    return row,sol.sol,url


def closest_phases(o1,o2,T1,T2):
    p=np.linspace(0,1,180,endpoint=False); a=o1(p*T1).T; b=o2(p*T2).T
    # Prefer nearby positions and velocities, not necessarily globally easiest transfer.
    diff=a[:,None,:]-b[None,:,:]; cost=np.sum(diff[:,:,:3]**2,axis=2)+.12*np.sum(diff[:,:,3:]**2,axis=2)
    i,j=np.unravel_index(np.argmin(cost),cost.shape); return float(p[i]),float(p[j])
