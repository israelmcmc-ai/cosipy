# Spectral bias of the relative-histogram IRF on DC3 data

Scripts used to locate the soft-index bias of signal-only fits with `IRFRelativeHistUnpolarized`
(`hist_nn`, `hist_simple`) on the DC3 Crab (`crab_powerlaw`) and GRB bn090424592.

They compare the **measured-energy spectrum** of the data with the one each response predicts at
the injected spectrum, independent of the unbinned folding, and fit the injected parameters from
`Em` alone. All of them take the work directory `W` as their first argument and use `W/data`,
`W/out` and `W/scripts` (a link to this folder).

```bash
W=/path/to/workdir; mkdir -p $W/out; ln -s $PWD $W/scripts
python download.py $W                 # ~45 GB peak, ~20 GB kept (both hist IRFs unzipped)
python project.py $W/data/ResponseContinuum.area.relative.nonsparse_smoothing1p0.h5 $W/out/proj_simple.npz
python project.py $W/data/relative_hist_irf_from_nf_response.h5 $W/out/proj_nn.npz
python exposure.py $W                 # dwell maps of the Crab (3 h, 3 months) and the GRB
python reduced_irf.py $W simple $W/data/ResponseContinuum.area.relative.nonsparse_smoothing1p0.h5
python reduced_irf.py $W nn $W/data/relative_hist_irf_from_nf_response.h5
# Em response matrices with the real IRF code (#31: PYTHONPATH=<irf-normalization worktree>), one at a time (memory)
for n in nn simple; do for w in crab3m crab3h grb; do python em_matrix.py $W $n ${w}_n32_occ0 $W/out/M_${n}_${w}.npz; done; done
python fit_em.py $W                   # Crab: index from Em alone, hist_nn / hist_simple / DC4 binned
python fit_grb.py $W                  # GRB: Band from Em alone
python cmp_matrix.py $W               # total area and photopeak fraction vs the DC4 binned response
python raw_disp.py $W                 # raw Epsilon distributions per Ei bin
for s in 1 2 3 4 5 6; do python nn_mc.py $W 100000 $s; done; python nn_mc_cmp.py $W   # NN response itself
```

- `reduced_irf.py` collapses Phi/Theta/Zeta to one bin each. The `Ei`/`Epsilon` behavior of the IRF
  (normalization, hats, selected fraction) is unchanged, so `em_matrix.py` evaluates the exact
  `_effective_area_cm2` with an `Em` selection of each bin, for photons on the exposure map.
- `predict_em.py`/`cmp_crab.py`/`cmp_phi.py` are an independent numpy version (bin contents as step
  functions); they agree with the real code to a few %.
- The Crab simulation has no Earth occultation (`occ0` exposure reproduces the counts to 3%).

## Results

See the PR/hand-off notes for the full numbers. In short (3 months of Crab, 5.26 M events,
injected index -2.00), fitting the index from the `Em` spectrum alone:

| Response | Data | Index |
|---|---|---|
| `hist_nn` | all events | -2.087 +- 0.001 |
| `hist_simple` | Distance >= 1 cm | -2.062 +- 0.001 |
| NN response `unpolarized_nfresponse_v1-01` (400k MC samples) | all events | -2.046 +- 0.004 |
| DC4 binned MEGAlib continuum response (`m2284`) | all events | -2.002 +- 0.001 |

- The injected truth is right: the DC3 sources were simulated over 100 keV - 10 MeV (the folding
  range too), and the MEGAlib binned response recovers -2.00 from the same events.
- `hist_nn` has the right total area (within 1% of the binned response for Ei >= 158 keV), but
  too little incomplete absorption at high Ei: the fraction of Em in the same 0.2-dex bin as Ei is
  0.25 vs 0.15 at 4-6.3 MeV. Half of it comes from the NN response itself, the rest from the
  midpoint-rule conversion (`relative_hist_irf_from_nf_response.py`), and it is already in the raw
  bin contents (Ei interpolation doesn't matter).
- `hist_simple` (Distance >= 1 cm) predicts 1.6x the observed events at Em = 100-126 keV (21% of
  the data passes the cut there, the response says 34%). This drives the GRB Band alpha to its
  upper limit (+3) in an Em-only fit, as in the unbinned fit with #31; `hist_nn` gives alpha
  -1.13 and the binned response -1.05 (injected -1.02).

### Epsilon interpolation vs bin-uniform (`em_matrix_step.py`, `fit_step_vs_hat.py`)

Same area and `Ei` interpolation, but each `Epsilon` bin's stored probability spread uniformly in
the bin instead of #31's hats. 3 months, index from `Em` alone:

| | 100 keV - 10 MeV | 200 keV - 5 MeV |
|---|---|---|
| `hist_nn`, hats (#31) | -2.087 | -2.107 |
| `hist_nn`, bin-uniform | -2.070 | -2.058 |
| `hist_simple`, hats (#31) | -2.062 | -2.112 |
| `hist_simple`, bin-uniform | -2.044 | -2.078 |
| NN response (MC) | -2.046 | -2.060 |
| NN response (MC), 3 h window only | -2.088 | -2.089 |

## Correction: Earth occultation (#37)

The tables above used the full livetime as exposure. The DC3 Crab simulation **does** include Earth
occultation: 23% of the livetime is occulted and the event rate then is 0.0016 Hz vs 1.036 Hz
(`occ_check.py`). The earlier "no occultation" conclusion came from `get_dwell_map(earth_occ=True)`,
which had the frame bug fixed in israelmcmc-ai/cosipy#37 (run `occ_check.py` with that branch).
The unbinned folding (adaptive `_earth_occ`, Trapz `get_earth_occ`) and the generators take a
`SkyCoord` and were never affected. Redone with the corrected exposure (`fit_occfix.py`):

| Em-only index, 3 months | 100 keV - 10 MeV | 200 keV - 5 MeV |
|---|---|---|
| NN response (MC) | -2.005 | -2.012 |
| `hist_nn`, hats (#31) | -2.044 | -2.058 |
| `hist_nn`, bin-uniform | -2.029 | -2.010 |
| `hist_simple`, hats (#31) | -2.010 | -2.056 |
| `hist_simple`, bin-uniform | -1.994 | -2.023 |
| DC4 binned (coarse treatment, not a precise reference) | -1.960 | |

So the NN response is unbiased, and most of the `hist_*` bias between 200 keV and 5 MeV comes from
the `Epsilon` hats of #31; the binned-response numbers above (-2.002) agreed with -2.00 only by
accident.
