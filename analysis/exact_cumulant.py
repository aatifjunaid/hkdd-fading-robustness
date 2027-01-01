"""Exact frame-level normalised C42 for pulse-shaped linear modulation through a (possibly time-varying)
multipath channel with arbitrary (sub-symbol) integer delays.

For a frame r(t) = sum_j d_j a_j(t), with a_j(t) = sum_k alpha_k(t) p(t - tau_k + off - j*sps) and i.i.d.
circular unit-power symbols d_j (E[d^2] = 0), expectation over the symbols gives, per sample t,
  E|r(t)|^2 = S_t,  E|r(t)|^4 = C42(d) Q_t + 2 S_t^2,  with S_t = sum_j |a_j(t)|^2, Q_t = sum_j |a_j(t)|^4.
Frame averages (over t) then give the exact expected normalised cumulant of the frame-averaged moments:
  C42~ = [ C42(d) <Q> + 2 Var_t(S) - E|<r^2>|^2 ] / <S>^2,
where the last term is the finite-frame bias of the |M20|^2 estimate:
  E|<r^2>|^2 = (1/L^2) sum_{t,s} [ 2 Re[(A A^H)_{ts}^2] + C42(d) sum_j a_j(t)^2 a_j(s)^*2 ].
This script checks the formula frame by frame against frames built with the dataset's own pulse
(rrc_taps) and the same channel model as data.apply_channel."""
import numpy as np, yaml, json
from data import rrc_taps, CONST
cfg = yaml.safe_load(open('config.yaml')); dc = cfg['data']
L, sps, span, pad = dc['L'], dc['sps'], dc['rrc_span'], dc['pad']; Lt = L + 2 * pad
C42D = {m: float(np.mean(abs(CONST[m])**4) - abs(np.mean(CONST[m]**2))**2 - 2) for m in ['QPSK', '16QAM', '8PSK']}

def channel_gains(ch, rng):
    """Same model as data.apply_channel; returns delays and gains alpha_k(t) (P, Lt)."""
    if ch is None: return [0], np.ones((1, Lt), complex)
    p = 10 ** (np.asarray(ch['powers_db'], float) / 10); p /= p.sum()
    K, fd, t = ch.get('K'), ch.get('fd', 0.0), np.arange(Lt)
    G = []
    for k, pk in enumerate(p):
        if fd > 0:
            g = np.zeros(Lt, complex)
            for _ in range(16):
                a = rng.uniform(0, 2*np.pi); ph = rng.uniform(0, 2*np.pi)
                g += np.exp(1j * (2*np.pi*fd*np.cos(a)*t + ph))
            g /= 4.0
        else:
            g = np.full(Lt, (rng.normal() + 1j*rng.normal()) / np.sqrt(2))
        if k == 0 and K:
            g = np.sqrt(K/(K+1))*np.exp(1j*rng.uniform(0, 2*np.pi)) + np.sqrt(1/(K+1))*g
        G.append(np.sqrt(pk) * g)
    return list(ch['delays']), np.array(G)

def one_frame(mod, ch, rng):
    beta = rng.uniform(*dc['beta_range']); P = rrc_taps(beta, sps, span)[0]; Lp = len(P)
    nsym = Lt // sps + 2 * span + 2; off = span * sps
    d = CONST[mod][rng.integers(0, len(CONST[mod]), nsym)]
    delays, G = channel_gains(ch, rng)
    tt = np.arange(pad, pad + L)                           # observed window
    j = np.arange(nsym)
    A = np.zeros((L, nsym), complex)                       # a_j(t)
    for dk, g in zip(delays, G):
        idx = tt[:, None] - dk + off - j[None, :] * sps    # pulse index
        valid = (idx >= 0) & (idx < Lp) & ((tt[:, None] - dk) >= 0)
        A += np.where(valid, P[np.clip(idx, 0, Lp-1)], 0) * g[tt][:, None]
    r = A @ d                                              # actual received frame (noiseless)
    S = (abs(A)**2).sum(1); Q = (abs(A)**4).sum(1)
    c = C42D[mod]
    R = A @ A.conj().T; B = (A**2) @ (A.conj()**2).T
    em20 = (2 * np.sum(R**2).real + c * np.sum(B).real) / L**2
    pred = (c * Q.mean() + 2 * S.var() - em20) / S.mean()**2
    m21 = np.mean(abs(r)**2); meas = (np.mean(abs(r)**4) - abs(np.mean(r**2))**2 - 2*m21**2) / m21**2
    return pred, meas

chs = {'ideal': None}
chs.update({k: v for k, v in cfg['channels'].items() if v})
chs.update(cfg['unseen_channels']); chs.update(cfg['harsh_channels'])
chs['flat_doppler_1e-3'] = {'delays': [0], 'powers_db': [0], 'K': None, 'fd': 0.001}
N = 500; out = {}
for mod in ['QPSK', '16QAM']:
    rng = np.random.default_rng(5)
    print(f"\n{mod} (C42 of symbols = {C42D[mod]:.3f})")
    print(f"  {'channel':26s} {'exact pred':>10s} {'simulated':>10s} {'diff':>7s} {'corr':>6s}")
    for name, ch in chs.items():
        pm = np.array([one_frame(mod, ch, rng) for _ in range(N)])
        corr = np.corrcoef(pm[:, 0], pm[:, 1])[0, 1] if pm[:, 0].std() > 1e-9 else float('nan')
        out.setdefault(mod, {})[name] = dict(pred=float(pm[:, 0].mean()), meas=float(pm[:, 1].mean()),
                                             meas_std=float(pm[:, 1].std()), corr=float(corr))
        print(f"  {name:26s} {pm[:,0].mean():10.3f} {pm[:,1].mean():10.3f} {pm[:,1].mean()-pm[:,0].mean():7.3f} {corr:6.2f}")
json.dump(out, open('exact_cumulant_results.json', 'w'), indent=1)
import csv
with open('exact_cumulant_results.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['modulation', 'channel', 'predicted', 'simulated', 'sim_std', 'per_frame_corr'])
    for mod in out:
        for name, v in out[mod].items(): w.writerow([mod, name, f"{v['pred']:.4f}", f"{v['meas']:.4f}", f"{v['meas_std']:.4f}", f"{v['corr']:.3f}"])
