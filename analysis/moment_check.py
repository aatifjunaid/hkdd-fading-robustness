"""moment_check.py - direct Monte Carlo check of Proposition 4 (expected frame moments).
For a fixed pulse and channel realisation (fixed matrix A), draws many independent symbol vectors and
compares the empirical means of M21, M42 and |M20|^2 with the closed forms, and the mean of the
frame ratio C42~ with C42-bar (the gap is the O(1/L) effect of fluctuations in M21).
Run from the code folder (needs data.py, config.yaml, exact_cumulant.py)."""
import types, numpy as np, yaml
src = open('exact_cumulant.py').read().split('def one_frame')[0]
m = types.ModuleType('ec'); exec(src, m.__dict__)
cfg = yaml.safe_load(open('config.yaml')); dc = cfg['data']
L, sps, span, pad = dc['L'], dc['sps'], dc['rrc_span'], dc['pad']; Lt = L + 2 * pad
M = 20000

def build_A(ch, rng):
    beta = rng.uniform(*dc['beta_range']); P = m.rrc_taps(beta, sps, span)[0]; Lp = len(P)
    nsym = Lt // sps + 2 * span + 2; off = span * sps
    delays, G = m.channel_gains(ch, rng); tt = np.arange(pad, pad + L); j = np.arange(nsym)
    A = np.zeros((L, nsym), complex)
    for dk, g in zip(delays, G):
        idx = tt[:, None] - dk + off - j[None, :] * sps
        valid = (idx >= 0) & (idx < Lp) & ((tt[:, None] - dk) >= 0)
        A += np.where(valid, P[np.clip(idx, 0, Lp - 1)], 0) * g[tt][:, None]
    return A

chs = {'ideal': None, 'rayleigh': cfg['channels']['rayleigh'], 'rayleigh_long': cfg['unseen_channels']['rayleigh_long'],
       'rayleigh_doppler': cfg['unseen_channels']['rayleigh_doppler'],
       'rayleigh_doppler_fast': cfg['harsh_channels']['rayleigh_doppler_fast']}
for mod in ['QPSK', '16QAM']:
    C = m.CONST[mod]; c = m.C42D[mod]
    for name, ch in chs.items():
        rng = np.random.default_rng(11); A = build_A(ch, rng)
        S = (abs(A)**2).sum(1); Q = (abs(A)**4).sum(1)
        R = A @ A.conj().T; B = (A**2) @ (A.conj()**2).T
        th = np.array([S.mean(), c * Q.mean() + 2 * (S**2).mean(), (2 * np.sum(R**2).real + c * np.sum(B).real) / L**2])
        cbar = (th[1] - th[2] - 2 * th[0]**2) / th[0]**2
        D = C[rng.integers(0, len(C), (M, A.shape[1]))]
        r = D @ A.T
        p2 = (abs(r)**2).mean(1); p4 = (abs(r)**4).mean(1); m20 = abs((r**2).mean(1))**2
        emp = np.array([p2.mean(), p4.mean(), m20.mean()]); se = np.array([p2.std(), p4.std(), m20.std()]) / np.sqrt(M)
        ratio = ((p4 - m20 - 2 * p2**2) / p2**2)
        z = (emp - th) / se
        print(f"{mod:6s} {name:22s} |z| of M21,M42,|M20|^2 = {abs(z[0]):4.1f},{abs(z[1]):4.1f},{abs(z[2]):4.1f}   "
              f"C42bar={cbar:+.4f}  E[ratio]={ratio.mean():+.4f} (+-{ratio.std()/np.sqrt(M):.4f})  gap={ratio.mean()-cbar:+.4f}")
