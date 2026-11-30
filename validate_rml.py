"""validate_rml.py - checks that our PyTorch re-implementations of the IEEE baselines are faithful,
by training them on RML2016.10a (the dataset of their papers) and comparing with the published accuracy.

  python validate_rml.py --data /content/drive/MyDrive/HKDD_project/data/RML2016.10a_dict.pkl
Protocol (as in Zhang et al., IEEE Commun. Lett. 2021): Keras-style initialisation as in the original code,
6:2:2 train/val/test split per (class, SNR),
LR halved when validation stalls, early stopping, best-validation weights kept (the 'plateau' recipe).
Writes btp/results/rml2016/<model>__seed<s>.json and prints our accuracy next to the published one.
"""
import os, json, pickle, argparse, time
import numpy as np

# Published accuracies on RML2016.10a. "highest" = best accuracy over SNRs; "average" = mean over all SNRs.
# Source for both rows: Zhang et al., IEEE Commun. Lett. 25(10):3287-3290, 2021 (Table of results; MCLDNN as
# re-evaluated there). Check these against the paper before quoting them.
REPORTED = {
    'PETCGDNN': {'highest': 91.36, 'average': 60.44},
    'MCLDNN':   {'highest': 92.95, 'average': None},
}


def load_rml(path):
    with open(path, 'rb') as f:
        d = pickle.load(f, encoding='latin1')                  # {(modulation, snr): array (N, 2, 128)}
    mods = sorted({k[0] for k in d}); snrs = sorted({k[1] for k in d})
    X, Y, S = [], [], []
    for m in mods:
        for s in snrs:
            x = np.asarray(d[(m, s)], np.float32)
            X.append(x); Y.append(np.full(len(x), mods.index(m))); S.append(np.full(len(x), s))
    return np.concatenate(X), np.concatenate(Y).astype(np.int64), np.concatenate(S).astype(np.int64), mods, snrs


def split_622(Y, S, seed):
    """6:2:2 split inside every (class, SNR) cell, so each split covers every class and SNR equally."""
    rng = np.random.default_rng(seed); tr, va, te = [], [], []
    for c in np.unique(Y):
        for s in np.unique(S):
            idx = rng.permutation(np.where((Y == c) & (S == s))[0]); n = len(idx)
            a, b = int(0.6 * n), int(0.8 * n)
            tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    return [np.sort(np.concatenate(z)) for z in (tr, va, te)]


def scores(pred, y, snr, snrs):
    per = [float((pred[snr == s] == y[snr == s]).mean()) for s in snrs]
    S = np.asarray(snrs)
    return {'per_snr': per, 'highest': 100 * max(per), 'average': 100 * float(np.mean(per)),
            'average_snr_ge0': 100 * float(np.mean(np.asarray(per)[S >= 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--data', default=None, help='path to RML2016.10a_dict.pkl')
    ap.add_argument('--models', nargs='+', default=['PETCGDNN', 'MCLDNN'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[42])
    ap.add_argument('--epochs', type=int, help='override max epochs (e.g. 2 for a test)')
    args = ap.parse_args()

    import yaml, torch
    from run_all import load_config
    from train import train_model, predict, set_seed, dev
    from models import n_params
    y_cfg, paths, base = load_config(args.config)
    data_path = args.data or os.path.join(paths['project_dir'], 'data', 'RML2016.10a_dict.pkl')
    out_dir = os.path.join(paths['results_dir'], 'rml2016'); os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    X, Y, S, mods, snrs = load_rml(data_path)
    print(f"RML2016.10a: {len(Y):,} frames, {len(mods)} classes, SNR {snrs[0]}..{snrs[-1]} dB, "
          f"length {X.shape[-1]} ({time.time() - t0:.0f}s)")
    cfg = {**base, **y_cfg['recipes']['plateau'], 'num_classes': len(mods), 'class_names': mods,
           'L': X.shape[-1], 'snr_list': snrs}
    if args.epochs:
        cfg['epochs'] = args.epochs
    print("device:", torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU (switch Colab to a T4 GPU)')

    for seed in args.seeds:
        tr, va, te = split_622(Y, S, seed)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
        dummy = lambda n: torch.zeros((n, 1), device=dev)                # IQ-only models ignore the features
        for name in args.models:
            out = os.path.join(out_dir, f'{name}__seed{seed}.json')
            sig = json.dumps([cfg['epochs'], cfg['lr'], cfg['early_stop'], seed, 'keras-init'], default=str)
            if os.path.exists(out):
                old = json.load(open(out))
                stopped_early = old.get('epochs_trained', 0) < cfg.get('min_epochs', 0)
                if old.get('sig') == sig and not stopped_early:
                    print("already done:", os.path.basename(out)); continue
                if stopped_early:
                    print(f"rerunning {os.path.basename(out)}: it stopped after {old.get('epochs_trained')} epochs "
                          f"(highest {old['test']['highest']:.1f}%), before the new minimum of {cfg['min_epochs']}")
            print(f"\n=== RML2016.10a  {name}  seed {seed} ===")
            set_seed(seed)
            model, hist = train_model(name, (T(X[tr]), dummy(len(tr)), T(Y[tr])), (T(X[va]), dummy(len(va)), T(Y[va])),
                                      cfg, 1, ckpt_path=os.path.join(out_dir, f'{name}__seed{seed}.ckpt'))
            p = predict(model, X[te], np.zeros((len(te), 1), np.float32), cfg)['pred']
            r = {'model': name, 'seed': seed, 'params': n_params(model), 'epochs_trained': len(hist),
                 'snr_list': snrs, 'test': scores(p, Y[te], S[te], snrs), 'reported': REPORTED.get(name), 'sig': sig}
            json.dump(r, open(out, 'w'))
            ck = os.path.join(out_dir, f'{name}__seed{seed}.ckpt')
            if os.path.exists(ck):
                os.remove(ck)
            print(f"    test: highest {r['test']['highest']:.2f}%  average {r['test']['average']:.2f}%  "
                  f"(published: {REPORTED.get(name)})")

    # per-seed results, so a failed seed is visible
    print("\nPer seed:")
    for f in sorted(os.listdir(out_dir)):
        if f.endswith('.json'):
            r = json.load(open(os.path.join(out_dir, f)))
            print(f"  {r['model']:9s} seed {r['seed']}: highest {r['test']['highest']:6.2f}%  average {r['test']['average']:6.2f}%  "
                  f"epochs {r['epochs_trained']}")
    # summary: ours (mean over seeds) next to the published numbers
    rows = []
    for name in args.models:
        rs = [json.load(open(os.path.join(out_dir, f))) for f in sorted(os.listdir(out_dir))
              if f.startswith(name + '__') and f.endswith('.json')]
        if not rs:
            continue
        hi = [r['test']['highest'] for r in rs]; av = [r['test']['average'] for r in rs]
        rep = REPORTED.get(name, {})
        rows.append(f"| {name} | {rs[0]['params']:,} | {np.mean(hi):.2f} ± {np.std(hi):.2f} | {rep.get('highest', '-')} | "
                    f"{np.mean(av):.2f} ± {np.std(av):.2f} | {rep.get('average') or '-'} | {len(rs)} |")
    md = ("| Model | Params | Ours: highest (%) | Published: highest (%) | Ours: average (%) | Published: average (%) | Seeds |\n"
          "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    open(os.path.join(out_dir, 'table_rml2016_validation.md'), 'w').write(md)
    print("\nRML2016.10a validation (ours vs published):\n" + md)


if __name__ == '__main__':
    main()
