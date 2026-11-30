"""train.py - training, evaluation and saving of one run.
Training loop, predict and summarize are the notebook's (Step 7), plus:
  - full seed control (cuDNN deterministic)
  - a checkpoint after every epoch, so a Colab disconnect resumes instead of restarting
  - per-run outputs: result.json (accuracy per SNR + confusion matrices), predictions.npz, model.pt
"""
import os, json, time, copy, random
import numpy as np, torch, torch.nn.functional as F
from models import build_model, n_params
from data import FeatureScaler, train_arrays

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batches(n, bs, shuffle):
    idx = torch.randperm(n, device=dev) if shuffle else torch.arange(n, device=dev)
    for i in range(0, n, bs):
        b = idx[i:i + bs]
        if shuffle and len(b) < 2:
            continue
        yield b


def total_loss(out, y, name, w):
    loss = F.cross_entropy(out['logits'], y)
    if 'HKDD' in name and w > 0:              # HKDD, HKDD_noatt, TFHKDD: three losses (paper eq. 31)
        loss = loss + w * (F.cross_entropy(out['logits_iq'], y) + F.cross_entropy(out['logits_ft'], y))
    return loss


def use_amp(cfg):
    return bool(cfg.get('use_amp', True)) and dev.type == 'cuda'


@torch.no_grad()
def predict(model, iq, ft, cfg, bs=2048):
    model.eval(); acc = {'pred': [], 'pred_iq': [], 'pred_ft': [], 'gate': []}
    for s in range(0, len(iq), bs):
        xb = torch.as_tensor(iq[s:s + bs], device=dev); fb = torch.as_tensor(ft[s:s + bs], device=dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp(cfg)):
            o = model(xb, fb)
        acc['pred'].append(o['logits'].argmax(1).cpu())
        if 'logits_iq' in o:
            acc['pred_iq'].append(o['logits_iq'].argmax(1).cpu()); acc['pred_ft'].append(o['logits_ft'].argmax(1).cpu())
        if 'gate' in o:
            acc['gate'].append(o['gate'].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in acc.items() if v}


def train_model(name, tr, va, cfg, n_feat, ckpt_path=None):
    """tr, va: (iq, ft, y) tensors on dev. Keeps the best-validation weights. Resumes from ckpt_path if present."""
    iq_a, ft_a, y_a = tr; iq_v, ft_v, y_v = va
    model = build_model(name, cfg, n_feat).to(dev)
    Opt = torch.optim.AdamW if cfg.get('optimizer', 'adam') == 'adamw' else torch.optim.Adam
    opt = Opt(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    plateau = cfg.get('lr_schedule', 'step') == 'plateau'
    if plateau:   # halve the LR when validation accuracy stalls; stop early (used for the fair-comparison runs)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=cfg['lr_gamma'],
                                                           patience=cfg['plateau_patience'])
    else:
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg['lr_step'], gamma=cfg['lr_gamma'])
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp(cfg))
    best, best_state, hist, start = -1.0, None, [], 1

    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        if scaler.is_enabled() and ck.get('scaler'):          # empty if the checkpoint was saved on a CPU runtime
            scaler.load_state_dict(ck['scaler'])
        best, best_state, hist, start = ck['best'], ck['best_state'], ck['hist'], ck['epoch'] + 1
        torch.set_rng_state(ck['rng_cpu'].cpu())          # RNG states must be CPU ByteTensors
        if dev.type == 'cuda' and ck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck['rng_cuda']])
        print(f"    resumed from epoch {ck['epoch']}")

    def early_stop(h):
        if not plateau or not h:
            return False
        if h[-1]['epoch'] < cfg.get('min_epochs', 0):                  # never stop a slow starter early
            return False
        best_ep = max(h, key=lambda e: e['val_acc'])['epoch']          # first epoch with the best val accuracy
        return h[-1]['epoch'] - best_ep >= cfg['early_stop']

    y_v_np = y_v.cpu().numpy()
    for ep in range(start, cfg['epochs'] + 1):
        if early_stop(hist):
            break
        model.train(); t0 = time.time(); ls = torch.zeros((), device=dev); n = 0
        for b in batches(len(y_a), cfg['batch_size'], True):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp(cfg)):
                loss = total_loss(model(iq_a[b], ft_a[b]), y_a[b], name, cfg['aux_loss_weight'])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ls += loss.detach() * len(b); n += len(b)
        va_acc = float((predict(model, iq_v, ft_v, cfg)['pred'] == y_v_np).mean())
        if plateau:
            if ep >= cfg.get('plateau_start', 1):                      # no LR cuts while the model is still warming up
                sched.step(va_acc)
        else:
            sched.step()
        hist.append({'epoch': ep, 'loss': float(ls) / n, 'val_acc': va_acc})
        if va_acc > best:
            best, best_state = va_acc, copy.deepcopy(model.state_dict())
        hist[-1]['lr'] = opt.param_groups[0]['lr']
        print(f"    [{name}] epoch {ep:2d}/{cfg['epochs']} loss {hist[-1]['loss']:.4f} val {va_acc:.4f} "
              f"lr {hist[-1]['lr']:.1e} ({time.time() - t0:.0f}s)")
        if ckpt_path:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'scaler': scaler.state_dict(), 'best': best, 'best_state': best_state, 'hist': hist,
                        'epoch': ep, 'rng_cpu': torch.get_rng_state(),
                        'rng_cuda': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None}, ckpt_path)
    if early_stop(hist):
        print(f"    early stop after epoch {hist[-1]['epoch']} (best val {best:.4f})")
    model.load_state_dict(best_state)
    return model, hist


def confusion(pred, y, snr, cfg):
    """cm[s, true, pred] for every SNR in cfg['snr_list'], plus the total over all SNRs."""
    C, S = cfg['num_classes'], cfg['snr_list']
    cm = np.zeros((len(S), C, C), np.int64)
    for i, s in enumerate(S):
        m = snr == s
        np.add.at(cm[i], (y[m], pred[m]), 1)
    return cm


def summarize(pd_, y, snr, cfg):
    r = {}
    per = lambda p: [float((p[snr == s] == y[snr == s]).mean()) for s in cfg['snr_list']]
    r['per_snr'] = per(pd_['pred']); r['overall'] = float((pd_['pred'] == y).mean())
    if 'pred_iq' in pd_:
        r['per_snr_iq_head'] = per(pd_['pred_iq']); r['per_snr_ft_head'] = per(pd_['pred_ft'])
    if 'gate' in pd_:
        g, e = pd_['gate'], cfg['emb_dim']
        r['gate_iq'] = [float(g[snr == s, :e].mean()) for s in cfg['snr_list']]
        r['gate_ft'] = [float(g[snr == s, e:].mean()) for s in cfg['snr_list']]
    r['confusion_per_snr'] = confusion(pd_['pred'], y, snr, cfg).tolist()   # [snr][true][pred]
    return r


def run_sig(cfg, extra):
    keep = {k: v for k, v in cfg.items() if k not in ('class_names',)}
    return json.dumps([keep, extra], sort_keys=True, default=str)


def prepare(data, cfg, train_ch, train_idx, feat_idx, seed):
    """Train/val split (fixed by seed), feature subset, scaler fitted on training data only, tensors on dev."""
    iq_a, ft_a = train_arrays(data, cfg, train_ch)
    Y = data['train']['y']
    if feat_idx is not None:
        ft_a = ft_a[:, feat_idx]
    idx = np.arange(len(Y)) if train_idx is None else np.asarray(train_idx)
    perm = np.random.default_rng(seed).permutation(idx)
    n_val = max(int(cfg['val_fraction'] * len(perm)), cfg['num_classes'])
    va_i, tr_i = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    scaler = FeatureScaler(cfg['feature_signed_log']).fit(ft_a[tr_i])
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    return dict(tr=(T(iq_a[tr_i]), T(scaler.transform(ft_a[tr_i])), T(Y[tr_i])),
                va=(T(iq_a[va_i]), T(scaler.transform(ft_a[va_i])), T(Y[va_i])),
                scaler=scaler, n_train=int(len(tr_i)), n_feat=ft_a.shape[1])


def run_one(data, cfg, exp, model_name, train_ch, test_chs, seed, results_dir,
            train_idx=None, feat_idx=None):
    """Train one model and test it on several channels. Skipped if already done with the same settings."""
    tag = f"{exp}__train-{train_ch}__{model_name}__seed{seed}"
    out_dir = os.path.join(results_dir, tag); os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, 'result.json')
    sig = run_sig(cfg, [model_name, train_ch, list(test_chs), seed,
                        None if train_idx is None else int(len(train_idx)),
                        None if feat_idx is None else [int(i) for i in feat_idx]])
    if os.path.exists(res_path):
        old = json.load(open(res_path))
        if old.get('sig') == sig:
            print("already done:", tag); return old
    ckpt = os.path.join(out_dir, 'checkpoint.pt')
    if os.path.exists(ckpt) and os.path.exists(os.path.join(out_dir, 'sig.txt')) \
            and open(os.path.join(out_dir, 'sig.txt')).read() != sig:
        os.remove(ckpt)                                         # settings changed: do not resume an old run
    open(os.path.join(out_dir, 'sig.txt'), 'w').write(sig)

    print(f"\n=== {tag} ===")
    P = prepare(data, cfg, train_ch, train_idx, feat_idx, seed)
    set_seed(seed)
    model, hist = train_model(model_name, P['tr'], P['va'], cfg, P['n_feat'], ckpt_path=ckpt)
    res = {'exp': exp, 'model': model_name, 'train': train_ch, 'seed': seed, 'n_train': P['n_train'],
           'epochs_trained': len(hist),
           'n_features': P['n_feat'], 'params': n_params(model), 'history': hist,
           'snr_list': cfg['snr_list'], 'class_names': cfg['class_names'], 'test': {}, 'sig': sig}
    preds = {}
    Y, SNR = data['test']['y'], data['test']['snr']
    for ch in test_chs:
        ft_t = data['test']['ft'][ch] if feat_idx is None else data['test']['ft'][ch][:, feat_idx]
        p = predict(model, data['test']['iq'][ch], P['scaler'].transform(ft_t), cfg)
        res['test'][ch] = summarize(p, Y, SNR, cfg)
        preds[ch] = p['pred'].astype(np.int8)
        print(f"    test on {ch:14s}: accuracy {res['test'][ch]['overall']:.4f}")
    np.savez_compressed(os.path.join(out_dir, 'predictions.npz'), y=Y.astype(np.int8), snr=SNR.astype(np.int8), **preds)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))
    json.dump(res, open(res_path, 'w'))
    if os.path.exists(ckpt):
        os.remove(ckpt)                                         # finished: the checkpoint is no longer needed
    del model, P
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return res
