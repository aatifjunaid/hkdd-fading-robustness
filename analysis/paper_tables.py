"""paper_tables.py - computes every number in the result tables and significance tests of the paper
from the summary CSVs written by run_all.py / evaluate_unseen.py (no training, no GPU).

  python paper_tables.py --results btp/results

Reads   summary_mean_std.csv (seen), summary_unseen_mean_std.csv, summary_harsh_mean_std.csv,
        summary_tdl_mean_std.csv
Prints  mean +- std (SNR >= 0 dB) for each table, gains of randomised over mixed training, and
        Welch t-tests (unequal seed counts) with Holm-Bonferroni correction per family.
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); a = ap.parse_args()
D = pd.concat([pd.read_csv(os.path.join(a.results, f)) for f in
               ['summary_mean_std.csv', 'summary_unseen_mean_std.csv', 'summary_harsh_mean_std.csv',
                'summary_tdl_mean_std.csv']], ignore_index=True)


def get(exp, model, test, train=None):
    q = D[(D.exp == exp) & (D.model == model) & (D.test == test)]
    if train is not None: q = q[q.train == train]
    if len(q) != 1: raise KeyError((exp, model, test, train, len(q)))
    r = q.iloc[0]; return float(r.acc_snr_ge0_mean), float(r.acc_snr_ge0_std), int(r.n_seeds)


def welch(x, y):
    (m1, s1, n1), (m2, s2, n2) = x, y
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    t = (m1 - m2) / np.sqrt(v1 + v2)
    nu = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    return m1 - m2, t, nu, 2 * stats.t.sf(abs(t), nu)


def holm(p, alpha=0.05):
    order = np.argsort(p); m = len(p); rej = np.zeros(m, bool)
    for i, k in enumerate(order):
        if p[k] <= alpha / (m - i): rej[k] = True
        else: break
    return rej


SEEN = ['ideal', 'rayleigh', 'rician', 'rayleigh_flat', 'rician_flat']
UNSEEN = ['rician_K1', 'rician_K10', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler']
HARSH = ['rayleigh_doppler_fast', 'rician_doppler_fast', 'rayleigh_delay30', 'rayleigh_long_doppler']
TDL = ['EPA5_5MHz', 'EVA70_5MHz', 'ETU300_5MHz', 'ETU300_1MHz']
IEEE = ['ideal', 'rayleigh', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast',
        'rayleigh_delay30']
fmt = lambda v: f"{v[0]:6.2f}+-{v[1]:4.2f} (n={v[2]})"


def block(title, rows, chans):
    print(f"\n== {title} ==")
    for lab, key in rows:
        print(f"  {lab:30s}", '  '.join(fmt(get(*key, c)) for c in chans))


ROWS_MAIN = [('HKDD ideal', ('E1', 'HKDD')), ('HKDD mixed', ('E3', 'HKDD')), ('TF-HKDD mixed', ('L3', 'TFHKDD')),
             ('TF-HKDD-144 mixed', ('L4', 'TFHKDD')), ('HKDD randomised', ('R1', 'HKDD'))]
block('Seen', ROWS_MAIN, SEEN)
block('Unseen', ROWS_MAIN[:2] + ROWS_MAIN[3:], UNSEEN)
block('Harsh', ROWS_MAIN[:2] + ROWS_MAIN[3:], HARSH)
ABL = [('mixed', ('E3', 'HKDD')), ('mixed+', ('M1', 'HKDD')), ('randomised', ('R1', 'HKDD')),
       ('no Doppler', ('A1', 'HKDD')), ('no LoS', ('A2', 'HKDD')), ('short delays', ('A3', 'HKDD'))]
block('Ablation', ABL, ['ideal', 'rayleigh'] + UNSEEN[2:] + UNSEEN[:1] + HARSH + ['ETU300_1MHz', 'ETU300_5MHz'])


def get_t(exp, model, test, train):
    try: return get(exp, model, test, train)
    except KeyError: return (np.nan, np.nan, 0)   # configuration not evaluated on this channel


print("\n== TDL (explicit) ==")
for lab, (e, m, tr) in [('HKDD ideal', ('E1', 'HKDD', 'ideal')), ('CNNIQ mixed', ('E3', 'CNNIQ', 'mixed')),
                        ('DNNTF mixed', ('E3', 'DNNTF', 'mixed')), ('HKDD mixed', ('E3', 'HKDD', 'mixed')),
                        ('HKDD mixed+', ('M1', 'HKDD', 'mixedplus')), ('CNNIQ rand', ('R1', 'CNNIQ', 'random')),
                        ('DNNTF rand', ('R1', 'DNNTF', 'random')), ('HKDD rand', ('R1', 'HKDD', 'random')),
                        ('TF-HKDD-144 rand', ('R1', 'TFHKDD', 'random')), ('A1 noDop', ('A1', 'HKDD', 'random_noDoppler')),
                        ('A2 noLoS', ('A2', 'HKDD', 'random_noLoS')), ('A3 short', ('A3', 'HKDD', 'random_shortDelay')),
                        ('HKDD p mixed', ('E3p', 'HKDD', 'mixed')), ('PET p mixed', ('E3p', 'PETCGDNN', 'mixed')),
                        ('MCL p mixed', ('E3p', 'MCLDNN', 'mixed')), ('PET tuned mixed', ('T2', 'PETCGDNN', 'mixed')),
                        ('MCL tuned mixed', ('T1', 'MCLDNN', 'mixed')), ('HKDD p rand', ('R1p', 'HKDD', 'random')),
                        ('PET p rand', ('R1p', 'PETCGDNN', 'random')), ('MCL p rand', ('R1p', 'MCLDNN', 'random')),
                        ('MCL tuned rand', ('T1', 'MCLDNN', 'random'))]:
    print(f"  {lab:20s}", '  '.join(fmt(get_t(e, m, c, tr)) for c in TDL))

print("\n== Gain randomised - mixed ==")
PAIRS = [('CNNIQ', ('E3', 'CNNIQ', 'mixed'), ('R1', 'CNNIQ', 'random')),
         ('DNNTF', ('E3', 'DNNTF', 'mixed'), ('R1', 'DNNTF', 'random')),
         ('HKDD', ('E3', 'HKDD', 'mixed'), ('R1', 'HKDD', 'random')),
         ('TF-HKDD-144', ('L4', 'TFHKDD', 'mixed'), ('R1', 'TFHKDD', 'random')),
         ('MCLDNN common', ('E3p', 'MCLDNN', 'mixed'), ('R1p', 'MCLDNN', 'random')),
         ('PET common', ('E3p', 'PETCGDNN', 'mixed'), ('R1p', 'PETCGDNN', 'random')),
         ('MCLDNN tuned', ('T1', 'MCLDNN', 'mixed'), ('T1', 'MCLDNN', 'random')),
         ('PET tuned', ('T2', 'PETCGDNN', 'mixed'), ('R1p', 'PETCGDNN', 'random'))]
GC = ['ideal', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast', 'ETU300_1MHz']
for lab, mk, rk in PAIRS:
    print(f"  {lab:15s}", '  '.join(f"{get_t(*rk[:2], c, rk[2])[0] - get_t(*mk[:2], c, mk[2])[0]:+6.2f}" for c in GC))

print("\n== IEEE comparison ==")
for lab, (e, m, tr) in [('HKDD mixed', ('E3p', 'HKDD', 'mixed')), ('PET mixed', ('E3p', 'PETCGDNN', 'mixed')),
                        ('PET mixed tuned 3e-3', ('T2', 'PETCGDNN', 'mixed')), ('MCL mixed', ('E3p', 'MCLDNN', 'mixed')),
                        ('MCL mixed tuned 5e-4', ('T1', 'MCLDNN', 'mixed')), ('HKDD rand', ('R1p', 'HKDD', 'random')),
                        ('PET rand', ('R1p', 'PETCGDNN', 'random')), ('PET rand 5e-4 (1 seed)', ('T1', 'PETCGDNN', 'random')),
                        ('MCL rand', ('R1p', 'MCLDNN', 'random')), ('MCL rand tuned 5e-4', ('T1', 'MCLDNN', 'random'))]:
    print(f"  {lab:24s}", '  '.join(fmt(get_t(e, m, c, tr)) for c in IEEE + ['ETU300_1MHz']))

FAMILIES = {
    'HKDD randomised vs mixed': [(('R1', 'HKDD', 'random'), ('E3', 'HKDD', 'mixed'), c) for c in ['ideal'] + UNSEEN + HARSH],
    'HKDD randomised vs mixed (3GPP)': [(('R1', 'HKDD', 'random'), ('E3', 'HKDD', 'mixed'), c) for c in TDL],
    'HKDD randomised vs mixed+': [(('R1', 'HKDD', 'random'), ('M1', 'HKDD', 'mixedplus'), c)
                                  for c in ['ideal', 'rayleigh', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler']
                                  + HARSH + ['ETU300_1MHz']],
    'Ablation: randomised vs no Doppler': [(('R1', 'HKDD', 'random'), ('A1', 'HKDD', 'random_noDoppler'), c)
                                           for c in ['rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast',
                                                     'rician_doppler_fast', 'ETU300_1MHz']],
    'Ablation: randomised vs short delays': [(('R1', 'HKDD', 'random'), ('A3', 'HKDD', 'random_shortDelay'), c)
                                             for c in ['rayleigh_long', 'rayleigh_delay30', 'rayleigh_long_doppler',
                                                       'ETU300_5MHz']],
    'Ablation: randomised vs no LoS': [(('R1', 'HKDD', 'random'), ('A2', 'HKDD', 'random_noLoS'), c)
                                       for c in ['ideal', 'rician', 'rician_K1', 'rician_K10', 'rician_doppler']],
    'HKDD vs PET-CGDNN (common, randomised)': [(('R1p', 'HKDD', 'random'), ('R1p', 'PETCGDNN', 'random'), c) for c in IEEE + ['ETU300_1MHz']],
    'HKDD vs PET-CGDNN (common, mixed)': [(('E3p', 'HKDD', 'mixed'), ('E3p', 'PETCGDNN', 'mixed'), c) for c in IEEE],
    'HKDD vs PET-CGDNN (tuned 3e-3, mixed)': [(('E3p', 'HKDD', 'mixed'), ('T2', 'PETCGDNN', 'mixed'), c) for c in IEEE],
    'HKDD vs MCLDNN (tuned 5e-4, randomised)': [(('R1p', 'HKDD', 'random'), ('T1', 'MCLDNN', 'random'), c) for c in IEEE],
    'TF-HKDD-144 vs HKDD (mixed)': [(('L4', 'TFHKDD', 'mixed'), ('E3', 'HKDD', 'mixed'), c)
                                    for c in ['rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast', 'rician_doppler_fast']],
    'HKDD 20 vs 228 features (mixed)': [(('F20', 'HKDD', 'mixed'), ('E3', 'HKDD', 'mixed'), c) for c in SEEN[:4]],
}
print("\n== Welch t-tests, Holm per family ==")
for fam, tests in FAMILIES.items():
    res = [welch(get_t(*x[:2], c, x[2]), get_t(*y[:2], c, y[2])) for x, y, c in tests]
    rej = holm(np.array([r[3] for r in res]))
    print(f"  {fam}")
    for (x, y, c), (d, t, nu, p), h in zip(tests, res, rej):
        print(f"    {c:24s} d={d:+6.2f} t={t:7.2f} nu={nu:5.1f} p={p:.2g} holm={'yes' if h else 'no'}")
