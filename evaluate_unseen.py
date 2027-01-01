"""evaluate_unseen.py - test already-trained models on channels they never saw in training.

No retraining: each run's saved model.pt is loaded, its feature scaler is rebuilt exactly
(same training data, same seed), and it is tested on the 'unseen_channels' in config.yaml.
The unseen test set uses the SAME transmitted frames and noise as the normal test set; only h(n) differs.

  python evaluate_unseen.py --only E3 L3 L4 R1         # which experiments to evaluate
Outputs: result_unseen.json in each run folder, and summary_unseen.csv / summary_unseen_mean_std.csv.
"""
import os, json, glob, time, argparse
import numpy as np, yaml
import data as D
from run_all import load_config


def labels(cfg, n_per):
    """y and snr in the generator's order (SNR blocks, then class blocks) - no need to regenerate."""
    C, S = cfg['num_classes'], cfg['snr_list']
    y = np.tile(np.repeat(np.arange(C), n_per), len(S)).astype(np.int64)
    snr = np.repeat(np.asarray(S), C * n_per).astype(np.int64)
    return y, snr


def load_train_features(base, paths):
    sig = D.gen_sig(base, base['n_train_per'], base['train_seed'])
    p = D._find_cache(base, paths, 'train', sig)
    if p is None:
        raise FileNotFoundError("training features not found - run run_all.py once first")
    z = np.load(p)
    return {ch: z[ch] for ch in base['channels']}


def rebuild_scaler(ft_train, base, run_cfg, train_ch, feat_idx, seed):
    """Same steps as train.prepare(), features only."""
    n = len(next(iter(ft_train.values())))
    if train_ch == 'mixed':
        chs = list(base['channels'])
        pick = np.random.default_rng(0).integers(0, len(chs), n)
        ft = np.empty_like(ft_train[chs[0]])
        for i, ch in enumerate(chs):
            ft[pick == i] = ft_train[ch][pick == i]
    else:
        ft = ft_train[train_ch]
    if feat_idx is not None:
        ft = ft[:, feat_idx]
    perm = np.random.default_rng(seed).permutation(np.arange(n))
    n_val = max(int(run_cfg['val_fraction'] * n), run_cfg['num_classes'])
    tr_i = np.sort(perm[n_val:])
    return D.FeatureScaler(run_cfg['feature_signed_log']).fit(ft[tr_i])


def build_unseen(base, paths, unseen, tag='unseen'):
    """IQ and features for the unseen channels on the test frames; features cached."""
    n_per, seed = base['n_test_per'], base['test_seed']
    t0 = time.time()
    iq, y, snr = D.generate_paired(base, n_per, seed, unseen)
    print(f"{tag}: generated {len(y):,} frames x {len(iq)} channels in {time.time() - t0:.0f}s")
    sig = D.gen_sig(dict(base, channels=unseen), n_per, seed)
    path = os.path.join(paths['cache_dir'], f'features_{tag}.npz')
    if os.path.exists(path) and str(np.load(path)['sig']) == sig:
        z = np.load(path); ft = {ch: z[ch] for ch in unseen}
        print(f"{tag}: features loaded from", path)
    else:
        ft = {}
        for ch in unseen:
            t0 = time.time(); ft[ch] = D.extract_features(iq[ch], power_norm=base['feature_power_norm'], verbose=True)
            print(f"{tag}/{ch}: features in {time.time() - t0:.0f}s")
        os.makedirs(paths['cache_dir'], exist_ok=True)
        np.savez(path, sig=sig, **ft)
    if base['iq_normalize']:
        for ch in iq:
            D.normalize_iq(iq[ch])
    return iq, ft, y, snr


def write_summary(results_dir, tag='unseen'):
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, '*', f'result_{tag}.json'))):
        r = json.load(open(f)); S = np.array(r['snr_list'])
        for ch, t in r['test'].items():
            p = np.array(t['per_snr'])
            rows.append({'exp': r['exp'], 'model': r['model'], 'train': r['train'], 'seed': r['seed'],
                         'features': r['n_features'], 'test': ch,
                         'acc_all_snr': 100 * p.mean(), 'acc_snr_ge0': 100 * p[S >= 0].mean(),
                         'acc_10dB': 100 * p[list(S).index(10)], 'acc_20dB': 100 * p[list(S).index(20)]})
    if not rows:
        print(f"no {tag} results yet"); return
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(results_dir, f'summary_{tag}.csv'), index=False)
    keys = ['exp', 'model', 'train', 'features', 'test']
    g = df.groupby(keys)
    ms = g[['acc_all_snr', 'acc_snr_ge0', 'acc_10dB', 'acc_20dB']].agg(['mean', 'std']).round(2)
    ms.columns = [f'{a}_{b}' for a, b in ms.columns]
    ms.insert(0, 'n_seeds', g['seed'].nunique())
    ms = ms.reset_index(); ms.to_csv(os.path.join(results_dir, f'summary_{tag}_mean_std.csv'), index=False)
    print(f"\n{tag.upper()} channels, mean accuracy at SNR >= 0 dB (%), mean ± std over seeds:")
    wide = ms.assign(v=ms['acc_snr_ge0_mean'].map('{:.2f}'.format) + ' ± ' + ms['acc_snr_ge0_std'].fillna(0).map('{:.2f}'.format))
    print(wide.pivot_table(index=['exp', 'model', 'features'], columns='test', values='v', aggfunc='first').to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--only', nargs='+', default=['E1', 'E3', 'L3', 'L4', 'R1', 'E3p', 'R1p', 'F20', 'B4'], help='experiments to evaluate')
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary table')
    ap.add_argument('--set', default='unseen_channels', help='channel set in config.yaml: unseen_channels, harsh_channels or tdl_channels')
    args = ap.parse_args()

    y_cfg, paths, base = load_config(args.config)
    unseen = y_cfg[args.set]
    tag = 'unseen' if args.set == 'unseen_channels' else args.set.replace('_channels', '')
    if args.summary:
        write_summary(paths['results_dir'], tag); return

    import torch
    from models import build_model
    from train import predict, summarize, dev
    print("device:", torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU')

    run_dirs = [d for d in sorted(glob.glob(os.path.join(paths['results_dir'], '*')))
                if os.path.exists(os.path.join(d, 'result.json')) and os.path.exists(os.path.join(d, 'model.pt'))]
    jobs = []
    for d in run_dirs:
        r = json.load(open(os.path.join(d, 'result.json')))
        run_cfg, extra = json.loads(r['sig'])          # the exact settings this run was trained with
        train_idx, feat_idx = extra[4], extra[5]
        if r['exp'] not in args.only or train_idx is not None:     # skip few-shot runs
            continue
        jobs.append((d, r, run_cfg, feat_idx))
    print(f"{len(jobs)} trained runs to evaluate on {len(unseen)} unseen channels: {list(unseen)}")
    if not jobs:
        return

    ft_train = load_train_features(base, paths)
    for _, r, c, _ in jobs:                              # training features of every training set used by the jobs
        name = r['train']
        if name in ft_train:
            continue
        if name == 'random' or name.startswith('random_'):
            ft_train[name] = D.random_train_split(base, paths, c['random_channel'], features_only=True, name=name)[1]
        elif 'mixed_channels' in c:
            ft_train[name] = D.mixed_train_split(base, paths, name, c['mixed_channels'], features_only=True)[1]
    y_tr_check, _ = labels(base, base['n_train_per'])
    assert len(y_tr_check) == len(next(iter(ft_train.values())))
    iq_u, ft_u, Y, SNR = build_unseen(base, paths, unseen, tag)

    for d, r, run_cfg, feat_idx in jobs:
        out_path = os.path.join(d, f'result_{tag}.json')
        if os.path.exists(out_path) and json.load(open(out_path)).get('unseen') == unseen:
            print("already done:", os.path.basename(d)); continue
        fi = None if feat_idx is None else np.asarray(feat_idx, int)
        scaler = rebuild_scaler(ft_train, base, run_cfg, r['train'], fi, r['seed'])
        model = build_model(r['model'], run_cfg, r['n_features']).to(dev)
        model.load_state_dict(torch.load(os.path.join(d, 'model.pt'), map_location=dev))
        res = {k: r[k] for k in ('exp', 'model', 'train', 'seed', 'n_features', 'params', 'snr_list', 'class_names')}
        res.update(unseen=unseen, test={})
        print(f"\n=== {os.path.basename(d)} ===")
        for ch in unseen:
            ft = ft_u[ch] if fi is None else ft_u[ch][:, fi]
            res['test'][ch] = summarize(predict(model, iq_u[ch], scaler.transform(ft), run_cfg), Y, SNR, run_cfg)
            print(f"    {tag} {ch:22s}: accuracy {res['test'][ch]['overall']:.4f}")
        json.dump(res, open(out_path, 'w'))
        del model
    write_summary(paths['results_dir'], tag)


if __name__ == '__main__':
    main()
