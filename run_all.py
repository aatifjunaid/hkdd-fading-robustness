"""run_all.py - runs every experiment in config.yaml for every seed, then writes summary tables.

Examples (run from the btp folder):
  python run_all.py --list                                   # show what would run
  python run_all.py --quick --only E1 --models HKDD          # 2-minute pipeline check (tiny data, 1 epoch)
  python run_all.py --seeds 42                               # everything, one seed
  python run_all.py --only E3 L3 L4 --seeds 42 43 44         # selected experiments, three seeds
  python run_all.py --summary                                # only rebuild the summary tables
"""
import os, json, glob, argparse, copy
import numpy as np, yaml


def resolve(p, root):
    return p if os.path.isabs(p) else os.path.join(root, p)


def load_config(path, quick=False):
    y = yaml.safe_load(open(path))
    paths = dict(y['paths'])
    root = paths['project_dir']
    paths['cache_dir'] = resolve(paths['cache_dir'] + ('_quick' if quick else ''), root)
    paths['results_dir'] = resolve(paths['results_dir'] + ('_quick' if quick else ''), root)
    base = {**y['data'], 'channels': y['channels'], **y['model']}
    if quick:
        base.update(n_train_per=50, n_test_per=25)
    return y, paths, base


def experiment_list(y, base, args):
    """One entry per (experiment, model): its full cfg, train channel, test channels, few-shot k, features."""
    out = []
    all_ch = list(base['channels'])
    for e in y['experiments']:
        if args.only and e['name'] not in args.only:
            continue
        cfg = {**base, **y['recipes'][e.get('recipe', 'paper')]}
        if 'batch_size' in e:
            cfg['batch_size'] = e['batch_size']
        if e['train'] == 'random':
            cfg['random_channel'] = y['random_channel']      # part of this run's signature only
        elif e['train'].startswith('random_'):               # ablation variant of the randomised channel
            cfg['random_channel'] = {**y['random_channel'], **y['random_variants'][e['train'][len('random_'):]]}
        elif e['train'] in y.get('mixed_sets', {}):          # custom mixed set: seen channels + extra families
            cfg['mixed_channels'] = {**y['channels'], **y['mixed_sets'][e['train']]}
        if args.epochs is not None:
            cfg['epochs'] = args.epochs
        elif args.quick:
            cfg['epochs'] = 1
        test = all_ch if e.get('test', 'all') == 'all' else list(e['test'])
        for m in e['models']:
            if args.models and m not in args.models:
                continue
            out.append(dict(exp=e['name'], model=m, train=e['train'], test=test, cfg=cfg,
                            k_shot=e.get('k_shot'), features=e.get('features', 'all')))
    return out


# ---------------- plots and tables ----------------
def save_plots(res, out_dir, snr_cm=6):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return
    S = np.array(res['snr_list'])
    fig, ax = plt.subplots(figsize=(6, 4))
    for ch, t in res['test'].items():
        ax.plot(S, t['per_snr'], 'o-', ms=3, label=ch)
    ax.set_xlabel('SNR (dB)'); ax.set_ylabel('accuracy'); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"{res['exp']} {res['model']} train={res['train']} seed={res['seed']}", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'accuracy.png'), dpi=150); plt.close()
    if snr_cm in res['snr_list']:
        i = res['snr_list'].index(snr_cm); names = res['class_names']
        chs = list(res['test'])
        fig, axs = plt.subplots(1, len(chs), figsize=(4.2 * len(chs), 4), squeeze=False)
        for ax, ch in zip(axs[0], chs):
            cm = np.array(res['test'][ch]['confusion_per_snr'][i], float)
            cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(cm, vmin=0, vmax=1, cmap='Blues')
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
            ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
            ax.set_title(f"{ch} @ {snr_cm} dB", fontsize=9); ax.set_xlabel('predicted', fontsize=7)
        axs[0, 0].set_ylabel('true', fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, f'confusion_{snr_cm}dB.png'), dpi=150); plt.close()


def write_summary(results_dir):
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, '*', 'result.json'))):
        r = json.load(open(f)); S = np.array(r['snr_list'])
        for ch, t in r['test'].items():
            p = np.array(t['per_snr'])
            rows.append({'exp': r['exp'], 'model': r['model'], 'train': r['train'], 'seed': r['seed'],
                         'features': r['n_features'], 'n_train': r['n_train'], 'params': r['params'], 'test': ch,
                         'acc_all_snr': 100 * p.mean(), 'acc_snr_ge0': 100 * p[S >= 0].mean(),
                         'acc_10dB': 100 * p[list(S).index(10)], 'acc_20dB': 100 * p[list(S).index(20)]})
    if not rows:
        print("no finished runs yet"); return
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(results_dir, 'summary_all_runs.csv'), index=False)
    keys = ['exp', 'model', 'train', 'features', 'test']
    g = df.groupby(keys)
    ms = g[['acc_all_snr', 'acc_snr_ge0', 'acc_10dB', 'acc_20dB']].agg(['mean', 'std']).round(2)
    ms.columns = [f'{a}_{b}' for a, b in ms.columns]
    ms.insert(0, 'n_seeds', g['seed'].nunique())
    ms.reset_index().to_csv(os.path.join(results_dir, 'summary_mean_std.csv'), index=False)
    print(f"\nsummary: {len(df)} rows -> summary_all_runs.csv, summary_mean_std.csv in {results_dir}")
    print(ms.reset_index()[keys + ['n_seeds', 'acc_snr_ge0_mean', 'acc_snr_ge0_std']].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--only', nargs='+', help='experiment names, e.g. E1 L3')
    ap.add_argument('--models', nargs='+', help='model names, e.g. HKDD TFHKDD')
    ap.add_argument('--epochs', type=int, help='override epochs (e.g. 1 for a test)')
    ap.add_argument('--quick', action='store_true', help='tiny data, 1 epoch, separate results folder')
    ap.add_argument('--list', action='store_true', help='print the run list and stop')
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary tables')
    args = ap.parse_args()

    y, paths, base = load_config(args.config, args.quick)
    os.makedirs(paths['results_dir'], exist_ok=True)
    if args.summary:
        write_summary(paths['results_dir']); return
    runs = experiment_list(y, base, args)
    print(f"{len(runs)} model runs x {len(args.seeds)} seed(s) = {len(runs) * len(args.seeds)} runs")
    for r in runs:
        print(f"  {r['exp']:6s} {r['model']:10s} train={r['train']:13s} features={r['features']} "
              f"k_shot={r['k_shot']} epochs={r['cfg']['epochs']} lr={r['cfg']['lr']}")
    if args.list:
        return

    import torch
    from data import load_dataset, fewshot_idx, feature_subset
    from train import run_one, dev
    print("device:", torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU (switch Colab to a T4 GPU)')
    need_random = any(r['train'] == 'random' for r in runs)
    extra = {}
    for r in runs:
        if r['train'].startswith('random_'):
            extra[r['train']] = ('random', r['cfg']['random_channel'])
        elif 'mixed_channels' in r['cfg']:
            extra[r['train']] = ('mixed', r['cfg']['mixed_channels'])
    data = load_dataset(base, paths, random_spec=y['random_channel'] if need_random else None, extra_train=extra)
    with open(os.path.join(paths['results_dir'], 'config_used.yaml'), 'w') as f:
        yaml.safe_dump(y, f, sort_keys=False)

    for seed in args.seeds:
        for r in runs:
            idx = fewshot_idx(data['train']['y'], data['train']['snr'], r['k_shot']) if r['k_shot'] else None
            feat = feature_subset(r['features'], base, paths)
            res = run_one(data, r['cfg'], r['exp'], r['model'], r['train'], r['test'], seed,
                          paths['results_dir'], train_idx=idx, feat_idx=feat)
            tag = f"{r['exp']}__train-{r['train']}__{r['model']}__seed{seed}"
            save_plots(res, os.path.join(paths['results_dir'], tag))
    write_summary(paths['results_dir'])


if __name__ == '__main__':
    main()
