"""tdl_descriptors.py - channel descriptors of the 3GPP TDL test channels (Table of the paper):
RMS delay spread, ISI span, L/Tc, and the exact expected normalised C42 ratio (QPSK, 16-QAM) from the
frame-level formula of exact_cumulant.py. Run from the code folder (needs data.py and config.yaml)."""
import sys, types, numpy as np, yaml
# import the exact-cumulant helpers without running that script's main loop
src = open('exact_cumulant.py').read().split('chs = {')[0]
mod = types.ModuleType('ec'); exec(src, mod.__dict__)
cfg = yaml.safe_load(open('config.yaml')); L, sps = cfg['data']['L'], cfg['data']['sps']
N = 400
for name, ch in cfg['tdl_channels'].items():
    p = 10 ** (np.array(ch['powers_db']) / 10); p /= p.sum(); d = np.array(ch['delays'], float)
    srms = np.sqrt((p * d**2).sum() - (p * d).sum()**2)
    fd = ch.get('fd', 0) or 0; LTc = L * fd / 0.423
    lam = 10 * np.log10(p[np.argmax(p)] / (1 - p[np.argmax(p)]))
    out = []
    for m in ['QPSK', '16QAM']:
        rng = np.random.default_rng(5)
        ideal = np.mean([mod.one_frame(m, None, rng)[0] for _ in range(N)])
        pm = np.array([mod.one_frame(m, ch, rng) for _ in range(N)])
        out += [pm[:, 0].mean() / ideal, pm[:, 1].mean() / ideal]
    print(f"{name:12s} sigma_tau={srms:5.2f} tau_max/Ns={d.max()/sps:4.2f} L/Tc={LTc:6.3f} Lambda={lam:+5.2f} dB  "
          f"QPSK ratio pred/sim={out[0]:.3f}/{out[1]:.3f}  16QAM={out[2]:.3f}/{out[3]:.3f}")
