# Redo the Em-only Crab fits with the occultation-corrected exposure (old full-livetime exposure for comparison).
import sys, glob, numpy as np, hdf5plugin, h5py
from astropy.io import fits
from astropy.time import Time
from scipy.optimize import minimize
S = sys.argv[1]
d = fits.open(f'{S}/data/crab_powerlaw_3months_unbinned_data_filtered_with_SAAcut.fits.gz')[1].data
Emd, D, t = d['Energies'], d['Distance'], d['TimeTags']
w3h = (t >= Time('2028-03-23 10:36:00').unix) & (t < Time('2028-03-23 13:36:00').unix)
ranges = {'100k-10M': slice(0, 20), '200k-5M': slice(3, 17)}
def fitM(M, Ec, dE, obs, sl):
    def nll(x):
        mu = (M @ (np.exp(x[0]) * Ec ** x[1] * dE))[sl]; return np.sum(mu - obs[sl] * np.log(mu))
    return minimize(nll, [np.log(4.947), -2.], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-7)).x[1]
def row(tag, M, E, em, obs):
    Ec = np.sqrt(E[1:] * E[:-1]); dE = np.diff(E); mu = M @ (4.94717 * Ec ** -2. * dE)
    print(f'{tag:44s} obs/pred {obs.sum()/mu.sum():.3f}  ' + '  '.join(f'{r}: {fitM(M, Ec, dE, obs, s):.3f}' for r, s in ranges.items()))
for name in ('nn', 'simple'):
    sel = (D >= 1) if name == 'simple' else np.ones(len(D), bool)
    for pre, lab in (('M', 'hats, no occ (old)'), ('Mfix', 'hats, occ fixed'), ('Mstepfix', 'bin-uniform, occ fixed')):
        Z = np.load(f'{S}/out/{pre}_{name}_crab3m.npz'); obs, _ = np.histogram(Emd[sel], Z['em'])
        row(f'hist_{name} 3m {lab}', Z['M'], Z['E'], Z['em'], obs)
    for pre, lab in (('M', 'hats, no occ (old)'), ('Mfix', 'hats, occ fixed')):
        Z = np.load(f'{S}/out/{pre}_{name}_crab3h.npz'); obs, _ = np.histogram(Emd[sel & w3h], Z['em'])
        row(f'hist_{name} 3h {lab}', Z['M'], Z['E'], Z['em'], obs)
# binned MEGAlib response
with h5py.File(f'{S}/data/binned_continuum.h5') as f:
    eff = f['DRM/EFF_AREA'][:]; ei = f['DRM/AXES/1'][:]; em = f['DRM/AXES/2'][:]
    R = np.zeros((768, 10, 10))
    for i in range(0, 768, 32): R[i:i+32] = f['DRM/COUNTS'][i:i+32].astype(float).sum(axis=(3, 4))
R *= eff[None, :, None]
X = np.load(f'{S}/out/exposure.npz')
for w, sel in (('crab3m', np.ones(len(D), bool)), ('crab3h', w3h)):
    for key, lab in (('occ0', 'no occ (old)'), ('occfix', 'occ fixed')):
        Rw = np.einsum('p,pie->ie', X[f'{w}_n8_{key}'], R); obs, _ = np.histogram(Emd[sel], em)
        def nll(x):
            g = x[1]; Fb = np.exp(x[0]) * (ei[1:] ** (g + 1) - ei[:-1] ** (g + 1)) / (g + 1); mu = Fb @ Rw
            return np.sum(mu - obs * np.log(mu))
        mu0 = (4.94717 * (1 / ei[:-1] - 1 / ei[1:])) @ Rw
        g = minimize(nll, [np.log(4.947), -2.], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-7)).x[1]
        print(f'binned m2284 {w} {lab:30s} obs/pred {obs.sum()/mu0.sum():.3f}  100k-10M: {g:.3f}')
# NN MC reweighted to the occultation-corrected exposure
T0, Tf = X['crab3m_n32_occ0'], X['crab3m_n32_occfix']
T0h, Tfh = X['crab3h_n32_occ0'], X['crab3h_n32_occfix']
fs = sorted(glob.glob(f'{S}/out/nnlog_mc_*.npz')); Ntot = sum(len(np.load(f)['E']) for f in fs)
E, A, Em, nrm, pix = [], [], [], [], []
for f in fs:
    z = np.load(f); n = len(z['E']); rng = np.random.default_rng(int(f.split('_')[-1].split('.')[0]))
    pix.append(rng.choice(len(T0), n, p=T0 / T0.sum())); E.append(z['E']); A.append(z['A']); Em.append(z['Em']); nrm.append(z['norm'] * n / Ntot)
E, A, Em, nrm, pix = map(np.concatenate, (E, A, Em, nrm, pix))
em = np.geomspace(100, 10000, 21)
def mc(w0, obs, sl):
    def nll(x):
        mu = np.histogram(Em, em, weights=w0 * np.exp(x[0]) * E ** x[1])[0][sl]; return np.sum(mu - obs[sl] * np.log(mu))
    return -2 + minimize(nll, [0, 0], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-7)).x[1]
for tag, wexp, sel in (('3m no occ (old)', np.ones_like(E), np.ones(len(D), bool)), ('3m occ fixed', Tf[pix] / T0[pix], np.ones(len(D), bool)),
                       ('3h occ fixed', Tfh[pix] / T0[pix], w3h)):
    obs, _ = np.histogram(Emd[sel], em); w0 = A * nrm * wexp
    print(f'NN MC {tag:38s} obs/pred {obs.sum()/np.histogram(Em, em, weights=w0)[0].sum():.3f}  ' + '  '.join(f'{r}: {mc(w0, obs, s):.3f}' for r, s in ranges.items()))
