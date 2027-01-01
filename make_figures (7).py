"""make_figures.py - builds every report figure and table from btp/results/ (no training).

  python make_figures.py
Writes to btp/results/figures/:
  fig1_ladder_seen.png        HKDD (ideal / mixed / randomised) and TF-HKDD-144 on the 5 training channels
  fig2_unseen.png             the same models on 5 unseen channels
  fig3_accuracy_vs_snr.png    accuracy vs SNR (mean, shaded ± std), ideal / Rayleigh / Rician
  fig4_branch_heads.png       inside HKDD: IQ head vs feature head vs fused output, per channel
  fig5_confusion_6dB.png      confusion matrices at 6 dB (averaged over seeds)
  fig8_fair_comparison.png    HKDD vs IEEE baselines, all with the same long-training plateau recipe
  fig7_mixed_vs_random.png    does randomised training help every architecture?
  fig6_harsh.png              harsher channels (Doppler 0.002, delays to 30), if evaluated
  table_seen / table_unseen / table_harsh (.csv, .md)    mean ± std, SNR >= 0 dB
"""
import os, json, glob, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_all import load_config

STEPS = [('E1', 'HKDD', 'HKDD, ideal training'),
         ('E3', 'HKDD', 'HKDD, mixed training'),
         ('L4', 'TFHKDD', 'TF-HKDD-144, mixed training'),
         ('R1', 'HKDD', 'HKDD, randomised training')]
COLORS = ['#9e9e9e', '#1f77b4', '#d62728', '#2ca02c']
# channel names as they appear in the paper's tables
NICE = {'ideal': 'Ideal', 'rayleigh': 'Rayleigh', 'rician': 'Rician', 'rayleigh_flat': 'Rayleigh flat',
        'rician_flat': 'Rician flat', 'rician_K1': 'Rician K=1', 'rician_K10': 'Rician K=10',
        'rayleigh_long': 'Long delays', 'rayleigh_doppler': 'Rayleigh + Doppler', 'rician_doppler': 'Rician + Doppler',
        'rayleigh_doppler_fast': 'Rayleigh fast Doppler', 'rician_doppler_fast': 'Rician fast Doppler',
        'rayleigh_delay30': 'Delays to 30', 'rayleigh_long_doppler': 'Long delays + Doppler'}
nice = lambda chs: [NICE.get(c, c) for c in chs]
YLAB = 'Accuracy, SNR ≥ 0 dB (%)'
SEEN = ['ideal', 'rayleigh', 'rician', 'rayleigh_flat', 'rician_flat']


def load_runs(results_dir, fname):
    runs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, '*', fname))):
        r = json.load(open(f))
        runs.setdefault((r['exp'], r['model']), []).append(r)
    return runs


def ge0(r, ch):
    S = np.array(r['snr_list']); return 100 * np.mean(np.array(r['test'][ch]['per_snr'])[S >= 0])


def stats(runs, key, ch):
    v = [ge0(r, ch) for r in runs.get(key, []) if ch in r['test']]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) if v else (np.nan, np.nan, 0)


def bar_figure(runs, chs, title, path):
    steps = [s for s in STEPS if (s[0], s[1]) in runs]
    fig, ax = plt.subplots(figsize=(11, 4.5)); w = 0.8 / len(steps); x = np.arange(len(chs))
    for i, (exp, model, lab) in enumerate(steps):
        m = [stats(runs, (exp, model), c) for c in chs]
        ax.bar(x + i * w, [a for a, _, _ in m], w, yerr=[s for _, s, _ in m], capsize=3,
               color=COLORS[STEPS.index((exp, model, lab))], label=lab)
    ax.set_xticks(x + w * (len(steps) - 1) / 2); ax.set_xticklabels(nice(chs))
    ax.set_ylabel(YLAB); ax.set_ylim(0, 100)   # no title inside the image: the paper's caption describes it
    for i, (exp, model, lab) in enumerate(steps):
        for k, c in enumerate(chs):
            m, sd, _ = stats(runs, (exp, model), c)
            if not np.isnan(m): ax.text(k + i * w, m + sd + 1, f'{m:.1f}', ha='center', fontsize=6)
    ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def table(runs, chs, path_base):
    import pandas as pd
    rows = []
    for exp, model, lab in [s for s in STEPS if (s[0], s[1]) in runs]:
        row = {'model': lab}
        for c in chs:
            m, s, n = stats(runs, (exp, model), c)
            row[c] = '' if n == 0 else f'{m:.2f} ± {s:.2f}'
        row['seeds'] = stats(runs, (exp, model), chs[0])[2]
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(path_base + '.csv', index=False)
    md = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    md += ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in df.values)
    open(path_base + '.md', 'w').write(md)
    print(md)


def snr_curves(runs, path, chs=('ideal', 'rayleigh', 'rician')):
    fig, axs = plt.subplots(1, len(chs), figsize=(5 * len(chs), 4.2), squeeze=False)
    for ax, ch in zip(axs[0], chs):
        for i, (exp, model, lab) in enumerate(STEPS):
            rs = [r for r in runs.get((exp, model), []) if ch in r['test']]
            if not rs: continue
            S = np.array(rs[0]['snr_list']); A = 100 * np.array([r['test'][ch]['per_snr'] for r in rs])
            ax.plot(S, A.mean(0), 'o-', ms=3, color=COLORS[i], label=lab)
            ax.fill_between(S, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=COLORS[i], alpha=.2)
        ax.set_title(f'test channel: {ch}'); ax.set_xlabel('SNR (dB)'); ax.set_ylim(0, 102); ax.grid(alpha=.3)
    axs[0, 0].set_ylabel('accuracy (%)'); axs[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def branch_heads(runs, path):
    keys = [k for k in [('E1', 'HKDD'), ('E3', 'HKDD'), ('R1', 'HKDD')] if k in runs]
    if not keys: return
    fig, axs = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 4.2), squeeze=False)
    names = {('E1', 'HKDD'): 'HKDD trained on ideal', ('E3', 'HKDD'): 'HKDD trained on mixed', ('R1', 'HKDD'): 'HKDD trained on randomised channels'}
    for ax, k in zip(axs[0], keys):
        rs = runs[k]; x = np.arange(len(SEEN)); w = 0.27
        for j, (field, lab, col) in enumerate([('per_snr_iq_head', 'IQ head', '#1f77b4'),
                                                ('per_snr_ft_head', 'feature head', '#ff7f0e'),
                                                ('per_snr', 'fused output', '#d62728')]):
            vals = []
            for c in SEEN:
                S = np.array(rs[0]['snr_list'])
                v = [100 * np.mean(np.array(r['test'][c][field])[S >= 0]) for r in rs if c in r['test']]
                vals.append((np.mean(v), np.std(v)))
            ax.bar(x + j * w, [a for a, _ in vals], w, yerr=[s for _, s in vals], capsize=2, color=col, label=lab)
        ax.set_xticks(x + w); ax.set_xticklabels(SEEN, fontsize=8); ax.set_ylim(0, 100)
        ax.set_title(names[k]); ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=8)
    axs[0, 0].set_ylabel('mean accuracy, SNR ≥ 0 dB (%)')
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def confusion_grid(runs, path, snr=6, chs=('ideal', 'rayleigh')):
    keys = [(e, m, l) for e, m, l in STEPS if (e, m) in runs]
    if not keys: return
    fig, axs = plt.subplots(len(chs), len(keys), figsize=(3.6 * len(keys), 3.6 * len(chs)), squeeze=False)
    for i, ch in enumerate(chs):
        for j, (e, m, lab) in enumerate(keys):
            rs = [r for r in runs[(e, m)] if ch in r['test']]; ax = axs[i, j]
            idx = rs[0]['snr_list'].index(snr); names = rs[0]['class_names']
            cm = sum(np.array(r['test'][ch]['confusion_per_snr'][idx], float) for r in rs)
            cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cm, vmin=0, vmax=1, cmap='Blues')
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
            ax.set_title(f"{lab.split(':')[0]} | {ch} | {100 * np.trace(cm) / len(names):.1f}%", fontsize=8)
    fig.suptitle(f'Confusion matrices at {snr} dB (rows = true, columns = predicted, averaged over seeds)', fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


PAIRS = [('CNNIQ (IQ only)', ('E3', 'CNNIQ'), ('R1', 'CNNIQ')),
         ('DNNTF (features only)', ('E3', 'DNNTF'), ('R1', 'DNNTF')),
         ('HKDD', ('E3', 'HKDD'), ('R1', 'HKDD')),
         ('TF-HKDD-144', ('L4', 'TFHKDD'), ('R1', 'TFHKDD')),
         ('MCLDNN', ('E3p', 'MCLDNN'), ('R1p', 'MCLDNN')),
         ('PET-CGDNN', ('E3p', 'PETCGDNN'), ('R1p', 'PETCGDNN')),
         ('LSTM2 [IEEE TCCN 2018]', ('E3', 'LSTM2'), ('R1', 'LSTM2'))]
PAIR_CHS = ['ideal', 'rayleigh', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast']


def mixed_vs_random(sets, out):
    """Does randomised training help every architecture? Mixed vs randomised, per model, seen + unseen + harsh."""
    import pandas as pd
    def st(key, ch):
        for runs in sets:
            m, s, n = stats(runs, key, ch)
            if n: return m, s, n
        return np.nan, np.nan, 0
    pairs = [p for p in PAIRS if st(p[1], 'ideal')[2] and st(p[2], 'ideal')[2]]
    if not pairs: return
    chs = [c for c in PAIR_CHS if any(st(p[1], c)[2] for p in pairs)]
    ncol = min(4, len(pairs)); nrow = -(-len(pairs) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.2 * nrow), squeeze=False, sharey=True)
    for ax in axs.flat[len(pairs):]:
        ax.axis('off')
    rows = []
    for ax, (name, km, kr) in zip(axs.flat, pairs):
        x = np.arange(len(chs)); w = 0.38
        for j, (key, lab, col) in enumerate([(km, 'mixed training', '#1f77b4'), (kr, 'randomised training', '#2ca02c')]):
            v = [st(key, c) for c in chs]
            ax.bar(x + j * w, [a for a, _, _ in v], w, yerr=[s for _, s, _ in v], capsize=2, color=col, label=lab)
        ax.set_xticks(x + w / 2); ax.set_xticklabels(nice(chs), rotation=35, ha='right', fontsize=7)
        ax.set_title(name, fontsize=9); ax.grid(alpha=.3, axis='y'); ax.set_ylim(0, 100)
        for c in chs:
            (a, sa, n1), (b, sb, n2) = st(km, c), st(kr, c)
            rows.append({'model': name, 'params': next((r['params'] for s in sets for r in s.get(kr, [])), ''), 'channel': c, 'mixed': f'{a:.2f} ± {sa:.2f}', 'randomised': f'{b:.2f} ± {sb:.2f}',
                         'gain': round(b - a, 2), 'seeds': min(n1, n2)})
    axs[0, 0].set_ylabel(YLAB); axs[0, 0].legend(fontsize=7, loc='upper right')
    plt.tight_layout(); plt.savefig(os.path.join(out, 'fig7_mixed_vs_random.png'), dpi=200); plt.close()
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'table_mixed_vs_random.csv'), index=False)
    md = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    md += ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in df.values)
    open(os.path.join(out, 'table_mixed_vs_random.md'), 'w').write(md)
    print('Table: mixed vs randomised training, SNR ≥ 0 dB (%)'); print(md)


FAIR_MODELS = [('HKDD', 'HKDD'), ('PETCGDNN', 'PET-CGDNN'), ('MCLDNN', 'MCLDNN')]
FAIR_CHS = ['ideal', 'rayleigh', 'rayleigh_long', 'rayleigh_doppler', 'rician_doppler', 'rayleigh_doppler_fast', 'rayleigh_delay30']


def fair_comparison(sets, out):
    """HKDD vs IEEE baselines, all trained with the SAME plateau recipe (E3p = mixed, R1p = randomised)."""
    import pandas as pd
    def st(key, ch):
        for runs in sets:
            m, s, n = stats(runs, key, ch)
            if n: return m, s, n
        return np.nan, np.nan, 0
    seen = sets[0]
    trainings = [(e, lab) for e, lab in [('E3p', 'mixed'), ('R1p', 'randomised')] if any((e, m) in seen for m, _ in FAIR_MODELS)]
    if not trainings: return
    rows = []
    for e, tlab in trainings:
        for m, mlab in FAIR_MODELS:
            if (e, m) not in seen: continue
            rs = seen[(e, m)]
            row = {'model': mlab, 'training': tlab, 'params': rs[0]['params'],
                   'epochs (mean)': round(float(np.mean([r.get('epochs_trained', np.nan) for r in rs])), 1)}
            for c in FAIR_CHS:
                a, s, n = st((e, m), c)
                row[c] = '' if n == 0 else f'{a:.2f} ± {s:.2f}'
            row['seeds'] = len(rs); rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, 'table_fair_comparison.csv'), index=False)
    md = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    md += ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in df.values)
    open(os.path.join(out, 'table_fair_comparison.md'), 'w').write(md)
    print('Table: fair comparison, same plateau recipe for every model, SNR >= 0 dB (%)'); print(md)
    chs = [c for c in FAIR_CHS if any(st((e, m), c)[2] for e, _ in trainings for m, _ in FAIR_MODELS)]
    fig, axs = plt.subplots(1, len(trainings), figsize=(8 * len(trainings), 4.4), squeeze=False, sharey=True)
    cols = ['#d62728', '#1f77b4', '#9e9e9e']
    for ax, (e, tlab) in zip(axs[0], trainings):
        x = np.arange(len(chs)); w = 0.8 / len(FAIR_MODELS)
        for j, (m, mlab) in enumerate(FAIR_MODELS):
            v = [st((e, m), c) for c in chs]
            ax.bar(x + j * w, [a for a, _, _ in v], w, yerr=[s for _, s, _ in v], capsize=2, color=cols[j], label=mlab)
        ax.set_xticks(x + w); ax.set_xticklabels(nice(chs), rotation=30, ha='right', fontsize=8); ax.set_ylim(0, 100)
        ax.set_title(f'{tlab.capitalize()} training', fontsize=10); ax.grid(alpha=.3, axis='y')
    axs[0, 0].set_ylabel(YLAB); axs[0, 0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'fig8_fair_comparison.png'), dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', default='config.yaml')
    args = ap.parse_args()
    y, paths, base = load_config(args.config)
    out = os.path.join(paths['results_dir'], 'figures'); os.makedirs(out, exist_ok=True)
    seen, unseen = load_runs(paths['results_dir'], 'result.json'), load_runs(paths['results_dir'], 'result_unseen.json')
    unseen_chs = list(y.get('unseen_channels', {}))

    bar_figure(seen, SEEN, '', os.path.join(out, 'fig1_ladder_seen.png'))
    print('Table: training channels, SNR ≥ 0 dB (%)'); table(seen, SEEN, os.path.join(out, 'table_seen'))
    if unseen:
        bar_figure(unseen, unseen_chs, '', os.path.join(out, 'fig2_unseen.png'))
        print('Table: unseen channels, SNR ≥ 0 dB (%)'); table(unseen, unseen_chs, os.path.join(out, 'table_unseen'))
    harsh = load_runs(paths['results_dir'], 'result_harsh.json')
    if harsh:
        harsh_chs = list(y.get('harsh_channels', {}))
        bar_figure(harsh, harsh_chs, '', os.path.join(out, 'fig6_harsh.png'))
        print('Table: harsher channels, SNR ≥ 0 dB (%)'); table(harsh, harsh_chs, os.path.join(out, 'table_harsh'))
    mixed_vs_random([seen, unseen, harsh], out)
    fair_comparison([seen, unseen, harsh], out)
    snr_curves(seen, os.path.join(out, 'fig3_accuracy_vs_snr.png'))
    branch_heads(seen, os.path.join(out, 'fig4_branch_heads.png'))
    confusion_grid(seen, os.path.join(out, 'fig5_confusion_6dB.png'))
    print('figures and tables saved in', out)


if __name__ == '__main__':
    main()
