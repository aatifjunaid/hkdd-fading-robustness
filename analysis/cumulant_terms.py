"""cumulant_terms.py - splits the exact frame-level C42~ (QPSK) into its three terms:
  pulse/multipath term C42(d)<Q>/<S>^2, power-variation term 2Var_t(S)/<S>^2, finite-frame term -E|<r^2>|^2/<S>^2.
Run from the code folder (needs data.py, config.yaml, exact_cumulant.py)."""
import types, numpy as np, yaml
src = open('exact_cumulant.py').read().split('def one_frame')[0]
m = types.ModuleType('ec'); exec(src, m.__dict__)
cfg = yaml.safe_load(open('config.yaml')); dc = cfg['data']
L, sps, span, pad = dc['L'], dc['sps'], dc['rrc_span'], dc['pad']; Lt = L + 2 * pad

def terms(mod, ch, rng):
    beta = rng.uniform(*dc['beta_range']); P = m.rrc_taps(beta, sps, span)[0]; Lp = len(P)
    nsym = Lt // sps + 2 * span + 2; off = span * sps
    delays, G = m.channel_gains(ch, rng); tt = np.arange(pad, pad + L); j = np.arange(nsym)
    A = np.zeros((L, nsym), complex)
    for dk, g in zip(delays, G):
        idx = tt[:, None] - dk + off - j[None, :] * sps
        valid = (idx >= 0) & (idx < Lp) & ((tt[:, None] - dk) >= 0)
        A += np.where(valid, P[np.clip(idx, 0, Lp - 1)], 0) * g[tt][:, None]
    S = (abs(A)**2).sum(1); Q = (abs(A)**4).sum(1); c = m.C42D[mod]
    R = A @ A.conj().T; B = (A**2) @ (A.conj()**2).T
    em20 = (2 * np.sum(R**2).real + c * np.sum(B).real) / L**2
    s2 = S.mean()**2
    return c * Q.mean() / s2, 2 * S.var() / s2, -em20 / s2

chs = {'ideal': None, 'rayleigh': cfg['channels']['rayleigh'], 'rayleigh_long': cfg['unseen_channels']['rayleigh_long'],
       'rayleigh_doppler': cfg['unseen_channels']['rayleigh_doppler'],
       'rayleigh_doppler_fast': cfg['harsh_channels']['rayleigh_doppler_fast'],
       'rayleigh_delay30': cfg['harsh_channels']['rayleigh_delay30']}
for name, ch in chs.items():
    rng = np.random.default_rng(5)
    t = np.array([terms('QPSK', ch, rng) for _ in range(300)]).mean(0)
    print(f"{name:24s} pulse/multipath {t[0]:+.3f}  power variation {t[1]:+.3f}  finite frame {t[2]:+.3f}  total {t.sum():+.3f}")
