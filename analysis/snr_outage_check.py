"""Step 2: checks that the dataset's SNR definition, channel normalisation and noise power match the
assumptions of the outage analysis (Proposition 4), using the exact generation path of data.generate_paired.

For every frame it separates the channel output s*h (before noise) from the noise w and measures
  instantaneous SNR = mean|s*h|^2 / mean|w|^2   (over the 512 observed samples).
Checks:
  1. Ideal channel: instantaneous SNR equals the nominal SNR (noise power is set correctly).
  2. Every fading channel: average received signal power is 1 (E|alpha|^2 = 1 normalisation).
  3. Flat fading: the fraction of frames below 0 dB matches the closed forms
       Rayleigh: 1 - exp(-1/snr),  Rician: 1 - Q1(sqrt(2K), sqrt(2(K+1)/snr)).
"""
import numpy as np, yaml, csv
from scipy import stats
from data import make_clean, apply_channel
cfg = yaml.safe_load(open('config.yaml')); dc = cfg['data']
L, sps, span, pad = dc['L'], dc['sps'], dc['rrc_span'], dc['pad']; Lt = L + 2 * pad
seed = cfg['data'].get('test_seed', 202) if isinstance(cfg['data'].get('test_seed', 202), int) else 202
n_per = 2000                                     # frames per SNR (more than the dataset, for tighter estimates)
snrs = [s for s in dc['snr_list'] if s >= 0]
chs = {'ideal': None, **{k: v for k, v in cfg['channels'].items() if v}}
K = cfg['channels']['rician_flat']['K']

def theory_out(ch_name, snr_lin, g0=1.0):
    if ch_name == 'rayleigh_flat': return 1 - np.exp(-g0 / snr_lin)
    if ch_name == 'rician_flat':   return stats.ncx2.cdf(2 * (K + 1) * g0 / snr_lin, 2, 2 * K)
    return np.nan

rows = []; summ = {c: {'pow': [], 'out_sim': [], 'out_th': [], 'deep': []} for c in chs}
for si, snr in enumerate(snrs):
    rng = np.random.default_rng([seed, si, 1])
    s = make_clean('QPSK', n_per, Lt, sps, span, dc['beta_range'], dc['fsk_h'], rng)
    sigma2 = 10 ** (-snr / 10)                                   # exactly as in generate_paired
    w = np.sqrt(sigma2 / 2) * (rng.normal(size=(n_per, L)) + 1j * rng.normal(size=(n_per, L)))
    pw = np.mean(abs(w)**2, 1)
    for chi, (name, ch) in enumerate(chs.items()):
        x = apply_channel(s, ch, np.random.default_rng([seed, si, 1, 1000 + chi]))[:, pad:pad + L]
        ps = np.mean(abs(x)**2, 1)                               # received signal power per frame
        inst = 10 * np.log10(ps / pw)
        out_sim = np.mean(inst < 0); out_th = theory_out(name, 10 ** (snr / 10))
        summ[name]['pow'].append(ps.mean()); summ[name]['out_sim'].append(out_sim)
        summ[name]['out_th'].append(out_th); summ[name]['deep'].append(np.mean(10*np.log10(ps) < -10))
        rows.append([name, snr, f"{ps.mean():.3f}", f"{np.median(inst):.2f}", f"{out_sim:.4f}", f"{out_th:.4f}"])
        if name == 'ideal':
            print(f"SNR {snr:2d} dB: ideal-channel median instantaneous SNR {np.median(inst):6.2f} dB")

print("\nchannel          mean rx power   P(inst SNR<0 dB) sim / theory (avg over 0..20 dB)   P(gain < -10 dB)")
for name, d in summ.items():
    th = np.nanmean(d['out_th']) if not np.all(np.isnan(d['out_th'])) else float('nan')
    print(f"{name:16s} {np.mean(d['pow']):10.3f}        {np.mean(d['out_sim']):.3f} / {th:.3f}"
          f"                              {np.mean(d['deep']):.3f}")
with open('snr_outage_results.csv', 'w', newline='') as f:
    wr = csv.writer(f); wr.writerow(['channel', 'snr_db', 'mean_rx_power', 'median_inst_snr_db', 'outage_sim', 'outage_theory'])
    wr.writerows(rows)
