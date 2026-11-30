# Earth occultation of the Crab/GRB with the fixed get_exposure, and whether the DC3 events avoid occulted times.
import sys, numpy as np, astropy.units as u, warnings
warnings.filterwarnings('ignore')
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy.io import fits
from cosipy.spacecraftfile import SpacecraftHistory
S = sys.argv[1]
sc = SpacecraftHistory.open(f'{S}/data/DC4_final_530km_3_month_with_slew_15sbins_GalacticEarth_SAA.fits')
srcs = {'crab': SkyCoord(l=184.56*u.deg, b=-5.78*u.deg, frame='galactic'),
        'grb': SkyCoord(l=21.293418951586656*u.deg, b=-42.384846594045484*u.deg, frame='galactic')}
res = dict(np.load(f'{S}/out/exposure.npz'))
for name, (src, t0, t1) in {'crab3h': ('crab', Time('2028-03-23 10:36:00'), Time('2028-03-23 13:36:00')),
                            'crab3m': ('crab', None, None),
                            'grb': ('grb', Time('2028-03-24 10:36:42'), Time('2028-03-24 10:36:51.921'))}.items():
    s = sc if t0 is None else sc.select_interval(t0, t1)
    for nside in (8, 32):
        m = s.get_dwell_map(srcs[src], nside=nside, earth_occ=True)
        res[f'{name}_n{nside}_occfix'] = (m.data * m.unit).to_value(u.s)
    print(f'{name}: livetime {res[f"{name}_n32_occ0"].sum():.0f} s, visible (buggy) {res[f"{name}_n32_occ1"].sum():.0f} s, visible (fixed) {res[f"{name}_n32_occfix"].sum():.0f} s')
np.savez(f'{S}/out/exposure.npz', **res)
# direct test: events per livetime when the Crab is visible vs occulted
occ = np.asarray(sc.get_earth_occ(srcs['crab']), bool)[:-1]
lt = sc.livetime.to_value(u.s); edges = sc.obstime.unix
for tag, fn in (('crab', 'crab_powerlaw_3months_unbinned_data_filtered_with_SAAcut.fits.gz'),):
    t = fits.open(f'{S}/data/{fn}')[1].data['TimeTags']
    i = np.clip(np.searchsorted(edges, t) - 1, 0, len(lt) - 1)
    n_occ, n_vis = np.sum(occ[i]), np.sum(~occ[i])
    print(f'{tag}: occulted livetime fraction {lt[occ].sum()/lt.sum():.3f}; events {n_vis} visible, {n_occ} occulted; '
          f'rate visible {n_vis/lt[~occ].sum():.4f} Hz, occulted {n_occ/max(lt[occ].sum(),1):.4f} Hz')
