# CR3BP LTMap v0.3

## Codespaces
Upload/extract this archive at the repository root (where app.py is), then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.runOnSave true
```
Open port 8501 via Codespaces Ports. Click **Solve nominal transfer**. The program queries JPL's periodic orbit API for southern L1 and L2 halos with strict 3 < C < 3.2, chooses the nearest catalog rows to your requested C, checks the canonical units and integrates the catalog orbit. It caches the raw response in data/. Default phases are selected by minimizing a sampled weighted state distance; disable auto to choose phases yourself. There is no invented fallback orbit.

The indirect collocation solver determines initial costates and free final time for the time objective, with fixed six-state endpoints, initial unit mass, free final mass, and H(tf)=0. It independently propagates the candidate via DOP853 and checks the endpoint, mass costate, Hamiltonian and path clearance. Multiple initial time guesses are attempted. Fuel is optional: fixed time (default 1.15 times nominal duration) and smoothed throttle continuation, not an exact bang-bang solution. A failed solve is reported and no false nominal is plotted. The numerical tolerance is 2e-5 canonical infinity norm for the independent residual checks. This is a first-order extremal solver; global/local minimality is not proven.

After solving, choose N, perturbation percentage, seed, and Line or Random sampling. Line uses a single seeded unit direction in 7-dimensional costate space with symmetric signed offsets; the maximum perturbation norm is percent of nominal costate norm. Random uses independent Gaussian entries with that percentage as the RMS relative norm. Each perturbation preserves initial state, engine, objective, and duration. Only completed collision-screened trajectories are rendered. Rejected samples leave gaps in line surfaces. Random samples are not connected into a surface. Terminal misses are reported separately; perturbations are not endpoint-constrained solutions. The plots use Moon-centered km and the negative normalized velocity costate.

Catalog documentation: https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html

## Limitations
Live JPL data was not accessible in the build environment; end-to-end halo solve and Streamlit launch are unverified. Collocation is sensitive to phase, thrust and time guess. Try alternate phase pairs or higher thrust if it fails. Collision events and dense sampling reduce but do not certify absence of grazing impacts. The solver does not yet implement pseudo-arclength or bifurcation detection.
