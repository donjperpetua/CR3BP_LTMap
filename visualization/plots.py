import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from dynamics.cr3bp import MOON,LU,TU
from dynamics.optimal import control

def plot_comparison(cases,output=None):
    fig=plt.figure(figsize=(12,5.8),layout='constrained')
    ax=fig.add_subplot(121,projection='3d'); sp=fig.add_subplot(122,projection='3d')
    phi,theta=np.meshgrid(np.linspace(0,2*np.pi,48),np.linspace(0,np.pi,25)); sphere=np.array([np.cos(phi)*np.sin(theta),np.sin(phi)*np.sin(theta),np.cos(theta)])
    ax.plot_surface(*(sphere*1737.4),color='#aeb4bd',alpha=.85,linewidth=0)
    sp.plot_wireframe(*sphere,rstride=4,cstride=6,color='#b4bdc8',alpha=.35,linewidth=.5)
    colors=['#176b87','#b44e32','#5c648c','#38815b']; allr=[]
    for i,(label,sol,engine,objective,rho) in enumerate(cases):
        color=colors[i%len(colors)]; y=sol.y.T; r=(y[:,:3]-MOON)*LU/1000; allr.append(r)
        c=[control(row,engine,objective,rho) for row in y]; u=np.array([a[0] for a in c]); d=np.array([a[1] for a in c]); idx=np.linspace(0,len(r)-1,24,dtype=int)
        ax.plot(*r.T,color=color,lw=1.8,label=label); ax.scatter(*r[[0,-1]].T,color=color,s=20)
        scale=max(np.ptp(r,axis=0).max()*.075,100); on=idx[u[idx]>.01]; off=idx[u[idx]<=.01]
        ax.quiver(*r[on].T,*d[on].T,length=scale,color=color,linewidth=.8,arrow_length_ratio=.25)
        ax.quiver(*r[off].T,*d[off].T,length=scale,color=color,alpha=.25,linewidth=.6)
        sp.plot(*d.T,color=color,lw=1.4,label=label); sp.scatter(*d[0],color=color,marker='o'); sp.scatter(*d[-1],color=color,marker='x')
    R=np.vstack([*allr,np.zeros((1,3))]); lim=max(np.abs(R).max()*1.12,2000)
    for axis in (ax,sp):
        axis.set_box_aspect((1,1,1)); axis.view_init(24,-58); axis.grid(True,alpha=.25); axis.legend(loc='upper left',fontsize=8)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel='Moon-relative x [km]',ylabel='Moon-relative y [km]',zlabel='Moon-relative z [km]',title='Synodic trajectory and commanded direction')
    sp.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel='$d_x$ [-]',ylabel='$d_y$ [-]',zlabel='$d_z$ [-]',title='Primer direction on the unit sphere')
    fig.suptitle('Earth–Moon CR3BP | Indirect low-thrust control',fontsize=15,fontweight='semibold')
    fig.text(.5,.005,'Arrows show direction, not acceleration magnitude; faint arrows indicate coast. Sphere: circle = start, cross = end.',ha='center',fontsize=8)
    if output: fig.savefig(output,dpi=220,bbox_inches='tight')
    return fig
