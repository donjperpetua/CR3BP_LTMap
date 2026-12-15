import streamlit as st
from visualization.constraints import plots
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dynamics.catalog import load_halo,closest_phases
from dynamics.transfer import solve_transfer
from dynamics.optimal import Engine
from dynamics.cr3bp import LU,TU,MOON
from analysis.families import perturb_nominal
from visualization.interactive import figure, objective_history

st.set_page_config(page_title='CR3BP LTMap',layout='wide')
st.title('CR3BP LTMap | Halo transfer laboratory')
st.caption('JPL southern L1 → southern L2 · indirect optimal control · collision-screened ensemble')
with st.sidebar:
    c1=st.number_input('L1 target Jacobi',3.001,3.199,3.10,step=.005,format='%.3f')
    c2=st.number_input('L2 target Jacobi',3.001,3.199,3.10,step=.005,format='%.3f')
    acc=st.slider('Initial T/m₀ (10⁻⁴ m/s²)',1.,10.,10.,.5)
    isp=st.number_input('Isp (s)',500.,10000.,3000.)
    clearance=st.number_input('Minimum lunar altitude (km)',0.,1000.,100.)
    auto=st.checkbox('Automatically select nearby orbit phases',True)
    p1=st.slider('Departure phase',0.,1.,.25,.005,disabled=auto)
    p2=st.slider('Arrival phase',0.,1.,.75,.005,disabled=auto)
    time_guess=st.number_input('Initial time guess (TU)',.05,5.,.6,step=.05)
    fuel=st.checkbox('Also solve fixed-time fuel objective',False)
    factor=st.slider('Fuel duration / time-optimal duration',1.05,2.,1.15,.05,disabled=not fuel)
    run=st.button('Solve nominal transfer',type='primary')
if run:
    st.session_state.pop('case',None);st.session_state.pop('ensemble',None)
    try:
        with st.spinner('Fetching JPL orbits and solving indirect boundary-value problem…'):
            r1,o1,url1=load_halo(1,c1);r2,o2,url2=load_halo(2,c2)
            if auto:p1,p2=closest_phases(o1,o2,r1['period'],r2['period'])
            x0=o1(p1*r1['period']);xf=o2(p2*r2['period']);engine=Engine(acc*1e-4,isp)
            time=solve_transfer(x0,xf,engine,'time',time_guess,clearance)
            orbits=[('L1 southern halo',o1(np.linspace(0,r1['period'],600))),('L2 southern halo',o2(np.linspace(0,r2['period'],600)))]
            case=dict(x0=x0,xf=xf,engine=engine,clearance=clearance,nominals=[time],orbits=orbits,rows=[r1,r2],phases=[p1,p2],urls=[url1,url2])
            st.session_state.case=case
            if fuel:
                try:case['nominals'].append(solve_transfer(x0,xf,engine,'fuel',time_guess,clearance,time,factor))
                except Exception as e:st.warning('Time solution retained. Fuel solve failed: '+str(e))
    except Exception as e:st.error('No verified nominal transfer: '+str(e))
if 'case' not in st.session_state:
    st.info('Select parameters and solve a nominal transfer first. No synthetic trajectory is substituted if the catalog or solver fails.');st.stop()
case=st.session_state.case;nominals=case['nominals'];x0=case['x0'];xf=case['xf'];engine=case['engine']
st.caption(f"Catalog C₁={case['rows'][0]['jacobi']:.9f}, C₂={case['rows'][1]['jacobi']:.9f} | phases {case['phases'][0]:.4f}, {case['phases'][1]:.4f} | T/m₀={engine.acceleration:.3g} m/s² | Isp={engine.isp:g} s")
st.dataframe(pd.DataFrame([dict(objective=m.objective,days=m.t[-1]*TU/86400,propellant_pct=100*(1-m.y[6,-1]),position_error_km=np.linalg.norm(m.y[:3,-1]-xf[:3])*LU/1000,velocity_error_mps=np.linalg.norm(m.y[3:6,-1]-xf[3:])*LU/TU,lambda_m_final=m.y[13,-1],sampled_min_altitude_km=m.altitude,rho=rho) for m,lam,rho in nominals]),hide_index=True)
with st.expander('Catalog records and nominal initial costates'):
    st.json(dict(catalog=case['rows'],phase=case['phases'],source=case['urls'],x0=x0.tolist(),xf=xf.tolist(),lambda0={m.objective:lam.tolist() for m,lam,rho in nominals}))
with st.form('ensemble_form'):
    a,b,c,d=st.columns(4)
    with a:count=st.number_input('N per objective',1,200,25)
    with b:percent=st.number_input('Costate perturbation (%)',0.,50.,1.,step=.1)
    with c:kind=st.selectbox('Sampling',['Line','Random'])
    with d:seed=st.number_input('Seed',0,2147483647,42)
    generate=st.form_submit_button('Generate ensemble')
if generate:
    with st.spinner('Propagating costate perturbations and screening impacts…'):
        st.session_state.ensemble=[m for n in nominals for m in perturb_nominal(x0,n,engine,int(count),percent,case['clearance'],int(seed),kind)]
        st.session_state.kind=kind;st.session_state.pop('select',None)
members=st.session_state.get('ensemble',[]);valid=[m for m in members if m.status=='Accepted'];bases=[n[0] for n in nominals];options=bases+valid
st.write(f'Ensemble accepted: {len(valid)} / {len(members)} · rejected: {len(members)-len(valid)}')
sel=st.selectbox('Selected trajectory',range(len(options)),format_func=lambda i: f'{options[i].objective.title()} '+('nominal' if i<len(bases) else f'perturbation {options[i].index+1}'),key='select');selected=options[sel]
frac=st.slider('Normalized transfer time',0.,1.,.5,.005)
a,b=st.tabs(['Moon-centered transfer','Thrust direction'])
with a:
    arrows=st.checkbox('Show thrust arrows',False)
    surface=bool(members and st.session_state.get('kind')=='Line' and st.checkbox('Show sampled surface',False))
    chart=figure(members,selected,frac,surface,False,arrows,case['orbits'],bases)
    for label,state,color in [('L1 departure',x0,'#00866b'),('L2 target',xf,'#b04365')]:
        x,y,z=(state[:3]-MOON)*LU/1000
        chart.add_scatter3d(x=[x],y=[y],z=[z],mode='markers+text',text=[label],
                            textposition='top center',marker=dict(size=5,color=color),
                            name=label,showlegend=False,hovertemplate=label+'<extra></extra>')
    chart.update_layout(height=620,scene_camera_eye=dict(x=1.55,y=1.55,z=1.25))
    st.plotly_chart(chart,key='trajectory')
    miss=np.linalg.norm(selected.y[:3,-1]-xf[:3])*LU/1000
    st.caption(f'Selected trajectory ends {miss:,.3f} km from the L2 halo target. Dashed lines show the two halo orbits.')
    if valid:
        spread=max(np.linalg.norm(m.y[:3,-1]-xf[:3])*LU/1000 for m in valid)
        st.caption(f'Thin lines show perturbations from the same departure. They are propagated without arrival correction. Largest final miss among accepted samples is {spread:,.1f} km.')
with b:st.plotly_chart(figure(members,selected,frac,surface,True,False,(),bases),use_container_width=True,key='sphere')
i=round(frac*(len(selected.t)-1));st.write(f'Time: {selected.t[i]*TU/86400:.3f} days | throttle: {selected.throttle[i]:.4f} | direction: {selected.d[i]}')
h=go.Figure();h.add_scatter(x=selected.t,y=selected.throttle,name='Throttle');h.add_vline(x=selected.t[i]);h.update_layout(xaxis_title='Time (TU)',yaxis_title='Throttle',height=300);st.plotly_chart(h,use_container_width=True)
st.subheader('Cumulative objective J(t)')
for base in bases:
    mode = base.objective
    n_valid = sum(m.objective == mode for m in valid)
    st.write(f'{mode.title()} objective | nominal and {n_valid} accepted samples')
    if mode == 'time':
        st.caption('J(t) = t. All samples use the same duration, so their curves coincide.')
    else:
        st.caption('J(t) is propellant consumed as a fraction of initial mass. A value of 0.01 means 1% consumed.')
    history = objective_history(base, valid, selected)
    history.add_vline(x=frac * base.t[-1], line_dash='dot', line_color='gray')
    st.plotly_chart(history, key='objective_' + mode)
st.subheader('Terminal constraints')
st.caption('Histories compare each state with the fixed arrival target. Only the final values are constrained. Accepted means propagation succeeded and passed clearance checks.')
penalty = st.number_input('Penalty weight', min_value=0., value=1., step=0.1)
st.latex(r'J_{aug}=J(t_f)+\frac{w}{2}\|q\|_2^2,\qquad q=\psi(t_f)/(2\times10^{-5})')
st.caption('Each nondimensional position and velocity component and the final mass costate must be within tolerance. Only free-time transfers also require H = 0. The penalty affects these charts only.')
for base, _, smoothing in nominals:
    mode = base.objective
    group = [m for m in valid if m.objective == mode]
    st.write(f'{mode.title()} objective | ' + ('time in TU' if mode == 'time' else 'fuel fraction'))
    histories, summary, rows = plots(base, group, selected, xf, engine, smoothing, penalty, frac)
    st.plotly_chart(histories, key='constraints_' + mode)
    passed = sum(r['passes'] for r in rows[:-1])
    st.write(f"Nominal {'passes' if rows[-1]['passes'] else 'fails'} | {passed} of {len(group)} accepted samples meet all terminal conditions")
    st.caption('Blue points pass every component check (largest ratio at most 1). Orange points fail. The diamond marks the nominal solution.')
    st.plotly_chart(summary, key='terminal_' + mode)
    table = pd.DataFrame(rows)
    with st.expander('Terminal values | ' + mode):
        st.dataframe(table, hide_index=True)
        st.download_button('Export terminal values', table.to_csv(index=False), mode+'_terminal.csv', key='export_'+mode)
if members:
    df=pd.DataFrame([dict(objective=m.objective,sample=m.index+1,parameter=m.angle,status=m.status,position_miss_km=np.linalg.norm(m.y[:3,-1]-xf[:3])*LU/1000 if m.status=='Accepted' else None,velocity_miss_mps=np.linalg.norm(m.y[3:6,-1]-xf[3:])*LU/TU if m.status=='Accepted' else None,min_altitude_km=m.altitude) for m in members]);st.dataframe(df,hide_index=True)
    st.download_button('Export ensemble diagnostics',df.to_csv(index=False),'ensemble.csv')
    if st.session_state.get('kind')=='Line':
        h=go.Figure()
        for mode in df.objective.unique():
            g=df[df.objective==mode];h.add_scatter(x=g.parameter,y=g.position_miss_km,mode='lines+markers',name=mode,connectgaps=False)
        h.update_layout(xaxis_title='Signed normalized costate perturbation',yaxis_title='Terminal position miss (km)');st.plotly_chart(h,use_container_width=True)
csv=pd.DataFrame(np.column_stack([selected.t,selected.y.T,selected.d,selected.throttle]),columns=['t_TU','x','y','z','vx','vy','vz','mass','lr_x','lr_y','lr_z','lv_x','lv_y','lv_z','lm','dx','dy','dz','throttle']);st.download_button('Export selected trajectory',csv.to_csv(index=False),'trajectory.csv')
st.info('Nominals satisfy numerically checked first-order conditions, not guaranteed global or local minima. Fuel uses a smoothed switching law. Perturbations retain the nominal duration and initial state but generally miss the arrival state. Collision-free does not imply boundary-value feasibility; sampled surfaces are not verified optimal branches.')
