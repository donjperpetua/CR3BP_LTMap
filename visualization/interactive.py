import numpy as np
import plotly.graph_objects as go
from dynamics.cr3bp import MOON, LU
COLORS={'time':'#2477a8','fuel':'#d18b38'}

def sphere(radius):
    a,b=np.meshgrid(np.linspace(0,2*np.pi,45),np.linspace(0,np.pi,24))
    return radius*np.cos(a)*np.sin(b),radius*np.sin(a)*np.sin(b),radius*np.cos(b)

def figure(members, selected, fraction, surface=True, directions=False, arrows=True, orbits=(), nominals=()):
    fig=go.Figure(); valid=[m for m in members if m.status=='Accepted']
    xyz=lambda m:m.d if directions else (m.y[:3].T-MOON)*LU/1000
    X,Y,Z=sphere(1 if directions else 1737.1)
    fig.add_surface(x=X,y=Y,z=Z,colorscale=[[0,'#a0a6ae'],[1,'#a0a6ae']],opacity=.13 if directions else .8,showscale=False,hoverinfo='skip',name='Unit sphere' if directions else 'Moon')
    for mode,color in COLORS.items():
        group=[m for m in valid if m.objective==mode]
        if surface:
            for a,b in zip(group,group[1:]):
                if b.index!=a.index+1: continue
                P,Q=xyz(a)[::8],xyz(b)[::8]; V=np.vstack([P,Q]); n=len(P); i=[];j=[];k=[]
                for s in range(n-1): i.extend([s,s+1]);j.extend([s+1,n+s+1]);k.extend([n+s,n+s])
                fig.add_mesh3d(x=V[:,0],y=V[:,1],z=V[:,2],i=i,j=j,k=k,color=color,opacity=.12,hoverinfo='skip',showlegend=False)
        for k,m in enumerate(group):
            P=xyz(m); chosen=m is selected
            fig.add_scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='lines',line=dict(color=color,width=6 if chosen else 2),opacity=1 if chosen else .45,name=mode.title(),legendgroup=mode,showlegend=k==0,hovertemplate=f'{mode} · sample {m.index+1}<extra></extra>')
            if chosen:
                i=round(fraction*(len(P)-1)); p=P[i]
                fig.add_scatter3d(x=[p[0]],y=[p[1]],z=[p[2]],mode='markers',marker=dict(color=color,size=6),showlegend=False)
                if arrows and not directions:
                    ids=np.arange(0,len(P),25);ids=ids[m.throttle[ids]>.05]; D=m.d[ids]; R=P[ids]; size=max(np.max(np.linalg.norm(P,axis=1))*.065,100)
                    if len(ids): fig.add_cone(x=R[:,0],y=R[:,1],z=R[:,2],u=D[:,0],v=D[:,1],w=D[:,2],anchor='tail',sizemode='absolute',sizeref=size,colorscale=[[0,color],[1,color]],showscale=False,hoverinfo='skip')
    if not directions:
        for name,orbit in orbits:
            P=(orbit[:3].T-MOON)*LU/1000
            fig.add_scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode="lines",line=dict(color="#78818b",width=3,dash="dash"),name=name)
    for m in nominals:
        P=xyz(m);fig.add_scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode="lines",line=dict(color=COLORS[m.objective],width=7),name=m.objective.title()+" nominal")
        if m is selected and arrows and not directions:
            ids=np.arange(0,len(P),25);ids=ids[m.throttle[ids]>.05];D=m.d[ids];R=P[ids]
            if len(ids):fig.add_cone(x=R[:,0],y=R[:,1],z=R[:,2],u=D[:,0],v=D[:,1],w=D[:,2],anchor="tail",sizemode="absolute",sizeref=max(np.max(np.linalg.norm(P,axis=1))*.065,100),colorscale=[[0,COLORS[m.objective]],[1,COLORS[m.objective]]],showscale=False)
        if m is selected:
            p=P[round(fraction*(len(P)-1))];fig.add_scatter3d(x=[p[0]],y=[p[1]],z=[p[2]],mode="markers",marker=dict(size=6,color=COLORS[m.objective]),showlegend=False)
    labels=['dₓ','dᵧ','d_z'] if directions else ['x Moon (km)','y Moon (km)','z Moon (km)']
    fig.update_layout(height=550,margin=dict(l=0,r=0,t=10,b=0),scene=dict(aspectmode='data',xaxis_title=labels[0],yaxis_title=labels[1],zaxis_title=labels[2]),uirevision='camera',legend=dict(orientation='h'))
    return fig
