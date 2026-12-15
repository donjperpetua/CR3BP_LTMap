"""Terminal diagnostics in the solver's nondimensional coordinates."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dynamics.cr3bp import LU, TU
from dynamics.transfer import vector_rhs, TERMINAL_TOL


def diagnostics(member, xf, engine, smoothing, penalty):
    y = member.y
    time = member.objective == 'time'
    rates = vector_rhs(y, engine, member.objective, smoothing)
    h = (1. if time else engine.B * member.throttle) + (y[7:] * rates[:7]).sum(axis=0)
    delta = y[:6] - np.asarray(xf)[:, None]
    dr = np.linalg.norm(delta[:3], axis=0) * LU / 1000
    dv = np.linalg.norm(delta[3:], axis=0) * LU / TU
    residual = np.r_[delta[:, -1], y[13, -1]]
    if time:
        residual = np.r_[residual, h[-1]]
    scaled = residual / TERMINAL_TOL
    cost = member.t[-1] - member.t[0] if time else y[6, 0] - y[6, -1]
    row = dict(position_km=dr[-1], velocity_m_s=dv[-1], lambda_m=y[13,-1],
               H=h[-1], max_ratio=np.max(abs(scaled)), norm=np.linalg.norm(scaled),
               passes=bool(np.max(abs(scaled)) <= 1), J=cost,
               J_aug=cost + .5 * penalty * (scaled @ scaled))
    return (dr, dv, y[13], h), row


def plots(nominal, members, selected, xf, engine, smoothing, penalty, fraction):
    histories = make_subplots(rows=2, cols=2, subplot_titles=[
        'Distance to target (km)', 'Velocity error (m/s)', 'Mass costate', 'Hamiltonian'])
    summary = make_subplots(rows=2, cols=2, subplot_titles=[
        'Largest tolerance ratio', 'Objective vs. residual norm',
        'Original objective J', 'Augmented objective J_aug'])
    rows = []
    for m in [*members, nominal]:
        base = m is nominal
        label = 'Nominal' if base else f'Sample {m.index+1}'
        values, row = diagnostics(m, xf, engine, smoothing, penalty)
        rows.append(dict(trajectory=label, **row))
        color = '#1473a6' if base else '#c66b17' if m is selected else '#8998a5'
        for k, series in enumerate(values):
            histories.add_scatter(x=m.t, y=series, name=label, mode='lines',
                line=dict(color=color, width=2.7 if base or m is selected else 1,
                          dash='dash' if base else 'solid'),
                opacity=1 if base or m is selected else .5,
                showlegend=k==0 and (base or m is selected),
                hovertemplate=label+'<br>t = %{x:.5g} TU<br>%{y:.6g}<extra></extra>',
                row=k//2+1, col=k%2+1)
    histories.add_vline(x=fraction*nominal.t[-1], line_dash='dot', line_color='gray')
    histories.update_xaxes(title_text='Time (TU)', row=2)
    labels = [r['trajectory'] for r in rows]
    colors = ['#1473a6' if r['passes'] else '#c25730' for r in rows]
    for k, field in enumerate(['max_ratio','J','J','J_aug']):
        summary.add_scatter(x=[r['norm'] for r in rows] if k==1 else labels,
            y=[r[field] for r in rows], text=labels, mode='markers',
            marker=dict(color=colors, size=8, symbol=['circle']*len(members)+['diamond']),
            showlegend=False, hovertemplate='%{text}<br>%{x}<br>%{y:.7g}<extra></extra>',
            row=k//2+1, col=k%2+1)
    summary.add_hline(y=1, line_dash='dot', row=1, col=1)
    summary.update_xaxes(title_text='Scaled L2 norm', row=1, col=2)
    for fig in (histories, summary):
        fig.update_layout(height=590, margin=dict(t=45,b=35), legend=dict(orientation='h'))
    return histories, summary, rows

