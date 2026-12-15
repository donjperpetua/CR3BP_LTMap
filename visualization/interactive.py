import numpy as np
import plotly.graph_objects as go
from dynamics.cr3bp import MOON, LU
COLORS={'time':'#2477a8','fuel':'#d18b38'}

def sphere(radius):
    a,b=np.meshgrid(np.linspace(0,2*np.pi,45),np.linspace(0,np.pi,24))
    return radius*np.cos(a)*np.sin(b),radius*np.sin(a)*np.sin(b),radius*np.cos(b)

def add_thrust_arrows(fig, points, member, color):
    # Draw in km so Plotly cannot rescale cones based on sample spacing.
    length = 0.05 * np.ptp(points, axis=0).max()
    if not length:
        return
    vertices = []
    for i in range(0, len(points), 25):
        if member.throttle[i] <= .05:
            continue
        direction = member.d[i]
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm == 0:
            continue
        unit = direction / norm
        tip = points[i] + length * unit
        base = tip - .28 * length * unit
        side = np.cross(unit, np.eye(3)[np.argmin(abs(unit))])
        wing = .14 * length * side / np.linalg.norm(side)
        vertices.extend([points[i], tip, base + wing, tip, base - wing, (None,) * 3])
    if vertices:
        x, y, z = zip(*vertices)
        fig.add_scatter3d(x=x, y=y, z=z, mode='lines', name='Thrust',
                          line=dict(color=color, width=4), connectgaps=False,
                          showlegend=False, hoverinfo='skip')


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
                    add_thrust_arrows(fig, P, m, COLORS[m.objective])
    if not directions:
        for name,orbit in orbits:
            P=(orbit[:3].T-MOON)*LU/1000
            fig.add_scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode="lines",line=dict(color="#78818b",width=3,dash="dash"),name=name)
    for m in nominals:
        P=xyz(m);fig.add_scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode="lines",line=dict(color=COLORS[m.objective],width=7),name=m.objective.title()+" nominal")
        if m is selected and arrows and not directions:
            add_thrust_arrows(fig, P, m, COLORS[m.objective])
        if m is selected:
            p=P[round(fraction*(len(P)-1))];fig.add_scatter3d(x=[p[0]],y=[p[1]],z=[p[2]],mode="markers",marker=dict(size=6,color=COLORS[m.objective]),showlegend=False)
    labels=['dₓ','dᵧ','d_z'] if directions else ['x Moon (km)','y Moon (km)','z Moon (km)']
    fig.update_layout(height=550,margin=dict(l=0,r=0,t=10,b=0),scene=dict(aspectmode='data',xaxis_title=labels[0],yaxis_title=labels[1],zaxis_title=labels[2]),uirevision='camera',legend=dict(orientation='h'))
    return fig


def objective_history(nominal, members, selected):
    mode = nominal.objective
    fig = go.Figure()
    group = [m for m in members if m.objective == mode and m.status == 'Accepted']
    for m in group + [nominal]:
        base = m is nominal
        chosen = m is selected
        elapsed = m.t - m.t[0]
        # Integrating B * throttle equals the decrease in normalized mass.
        cost = elapsed if mode == 'time' else m.y[6, 0] - m.y[6]
        label = 'Nominal' if base else f'Sample {m.index + 1}'
        fig.add_scatter(
            x=elapsed, y=cost, mode='lines', name=label,
            line=dict(color='#2477a8' if base else '#d18b38',
                      width=3 if chosen or base else 1.5,
                      dash='dash' if base else 'solid'),
            opacity=1 if chosen or base else .45,
            showlegend=chosen or base, hovertemplate=label +
            '<br>t = %{x:.5f} TU<br>J = %{y:.8g}<extra></extra>')
    fig.update_layout(height=330, margin=dict(t=20, b=40),
                      xaxis_title='Elapsed time (TU)',
                      yaxis_title='J(t) ? time (TU)' if mode == 'time' else 'J(t) ? fuel fraction',
                      legend=dict(orientation='h'))
    return fig
