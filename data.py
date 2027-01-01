"""data.py - signal generator, fading channels, the 228 handcrafted features, and dataset loading.
Generator and feature code are copied unchanged from HKDD_Gap1_TFHKDD_Colab (Step 3)."""
import os, json, time
# ===================== SIGNAL GENERATOR (follows the HKDD paper, Sec. VI-A) =====================
import numpy as np
from scipy.signal import fftconvolve
from math import factorial
from collections import defaultdict

MODS = ['BPSK', 'QPSK', '8PSK', 'OQPSK', '2FSK', '4FSK', '8FSK',
        '16QAM', '32QAM', '64QAM', '4PAM', '8PAM']          # same order as the official dataset

def _unit(c):
    c = np.asarray(c, dtype=complex)
    return c / np.sqrt(np.mean(np.abs(c) ** 2))

def _psk(M):
    return np.exp(1j * 2 * np.pi * np.arange(M) / M)

def _qam_square(M):
    m = int(round(np.sqrt(M))); lv = np.arange(-(m - 1), m, 2)
    return (lv[:, None] + 1j * lv[None, :]).ravel()

def _qam32():                                  # 6x6 grid without the 4 corners = cross 32QAM
    lv = np.arange(-5, 6, 2); p = (lv[:, None] + 1j * lv[None, :]).ravel()
    return p[~((np.abs(p.real) == 5) & (np.abs(p.imag) == 5))]

def _pam(M):
    return np.arange(-(M - 1), M, 2).astype(complex)

CONST = {'BPSK': _psk(2), 'QPSK': _psk(4), '8PSK': _psk(8), 'OQPSK': _psk(4) * np.exp(1j * np.pi / 4),
         '16QAM': _qam_square(16), '32QAM': _qam32(), '64QAM': _qam_square(64),
         '4PAM': _pam(4), '8PAM': _pam(8)}
CONST = {k: _unit(v) for k, v in CONST.items()}
FSK_M = {'2FSK': 2, '4FSK': 4, '8FSK': 8}

def rrc_taps(beta, sps, span):
    """Root-raised-cosine filter, unit energy. beta: array (n,) -> taps (n, span*sps+1)."""
    beta = np.atleast_1d(beta).astype(float)[:, None]
    t = np.arange(-span * sps // 2, span * sps // 2 + 1)[None, :] / sps
    with np.errstate(divide='ignore', invalid='ignore'):
        h = (np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta))) / \
            (np.pi * t * (1 - (4 * beta * t) ** 2))
    h = np.where(t == 0, 1 - beta + 4 * beta / np.pi, h)
    special = np.isclose(np.abs(t), 1 / (4 * beta))
    hs = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    h = np.where(special, np.broadcast_to(hs, h.shape), h)
    return h / np.sqrt((h ** 2).sum(axis=1, keepdims=True))

def make_clean(mod, n, L_tot, sps, span, beta_range, fsk_h, rng):
    """n clean baseband frames of length L_tot (unit average power)."""
    if mod in FSK_M:                                            # continuous-phase FSK (no RRC)
        M = FSK_M[mod]; nsym = L_tot // sps + 2
        sym = rng.integers(0, M, (n, nsym))
        f = (2 * sym - M + 1) / 2 * fsk_h / sps                 # tone frequency, cycles/sample
        ph = 2 * np.pi * np.cumsum(np.repeat(f, sps, axis=1), axis=1) + rng.uniform(0, 2 * np.pi, (n, 1))
        s = np.exp(1j * ph)[:, :L_tot]
    else:
        c = CONST[mod]; nsym = L_tot // sps + 2 * span + 2
        sym = c[rng.integers(0, len(c), (n, nsym))]
        x = np.zeros((n, nsym * sps), complex)
        if mod == 'OQPSK':                                      # Q rail delayed by half a symbol
            x[:, ::sps] = sym.real
            x[:, sps // 2::sps] += 1j * sym.imag
        else:
            x[:, ::sps] = sym
        taps = rrc_taps(rng.uniform(*beta_range, n), sps, span)  # roll-off random per frame
        y = fftconvolve(x, taps, mode='full', axes=1)
        off = span * sps
        s = y[:, off:off + L_tot]
    return s / np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))

def apply_channel(s, ch, rng):
    """Multipath channel h(n) = sum_k g_k(n) delta(n - d_k); average power normalised to 1.
    ch = None (ideal) or dict(delays=[...], powers_db=[...], K=None or linear Rician K, fd=Doppler)."""
    if ch is None:
        return s
    if ch.get('type') == 'random':
        return apply_random_channel(s, ch, rng)
    n, Lt = s.shape
    p = 10 ** (np.asarray(ch['powers_db'], float) / 10); p = p / p.sum()
    K, fd, t = ch.get('K'), ch.get('fd', 0.0), np.arange(Lt)[None, :]
    out = np.zeros_like(s)
    for k, (d, pk) in enumerate(zip(ch['delays'], p)):
        if fd > 0:                                               # time-varying (Clarke, sum of sinusoids)
            Ms = 16; g = np.zeros((n, Lt), complex)
            for _ in range(Ms):
                a = rng.uniform(0, 2 * np.pi, (n, 1)); ph = rng.uniform(0, 2 * np.pi, (n, 1))
                g += np.exp(1j * (2 * np.pi * fd * np.cos(a) * t + ph))
            g /= np.sqrt(Ms)
        else:                                                    # block fading: constant over the frame
            g = (rng.normal(size=(n, 1)) + 1j * rng.normal(size=(n, 1))) / np.sqrt(2)
        if k == 0 and K:                                         # Rician: add line-of-sight part to first path
            g = np.sqrt(K / (K + 1)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 1))) + np.sqrt(1 / (K + 1)) * g
        sh = np.zeros_like(s); sh[:, d:] = s[:, :Lt - d]
        out += np.sqrt(pk) * g * sh
    return out

def apply_random_channel(s, spec, rng):
    """Randomised channel: EVERY frame gets its own random channel (ours, for robust training).
    Per frame: ideal with prob p_ideal; otherwise 1..max paths, delays random in [1, max_delay] samples,
    exponentially decaying powers, Rician line of sight with prob p_los (K drawn from K_range),
    Doppler with prob p_doppler (fd drawn from fd_range). Average power normalised to 1."""
    n, Lt = s.shape
    t = np.arange(Lt)[None, :]
    P = int(spec['n_paths'][1])
    n_paths = rng.integers(spec['n_paths'][0], P + 1, n)
    d = np.sort(rng.integers(1, spec['max_delay'] + 1, (n, P - 1)), axis=1)
    delays = np.concatenate([np.zeros((n, 1), int), d], axis=1)
    active = np.arange(P)[None, :] < n_paths[:, None]
    decay = rng.uniform(*spec['decay_db_per_sample'], (n, 1))
    p = 10 ** (-decay * delays / 10) * active
    p = p / p.sum(axis=1, keepdims=True)
    K = np.where(rng.random(n) < spec['p_los'], rng.uniform(*spec['K_range'], n), 0.0)[:, None]
    fd = np.where(rng.random(n) < spec['p_doppler'], rng.uniform(*spec['fd_range'], n), 0.0)
    dop = np.where(fd > 0)[0]
    out = np.zeros_like(s)
    for k in range(P):
        g = np.repeat((rng.normal(size=(n, 1)) + 1j * rng.normal(size=(n, 1))) / np.sqrt(2), Lt, axis=1)
        if dop.size:                                            # time-varying gain (Clarke, sum of sinusoids)
            Ms = 16; gd = np.zeros((dop.size, Lt), complex)
            for _ in range(Ms):
                a = rng.uniform(0, 2 * np.pi, (dop.size, 1)); ph = rng.uniform(0, 2 * np.pi, (dop.size, 1))
                gd += np.exp(1j * (2 * np.pi * fd[dop, None] * np.cos(a) * t + ph))
            g[dop] = gd / np.sqrt(Ms)
        if k == 0:                                              # line of sight on the first path
            g = np.sqrt(K / (K + 1)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 1))) + np.sqrt(1 / (K + 1)) * g
        idx = t - delays[:, k:k + 1]
        sh = np.where(idx >= 0, np.take_along_axis(s, np.clip(idx, 0, None), axis=1), 0)
        out += np.sqrt(p[:, k:k + 1]) * g * sh
    ideal = rng.random(n) < spec['p_ideal']
    out[ideal] = s[ideal]
    return out

def generate_paired(cfg, n_per, seed, channels):
    """Paired dataset: the SAME transmitted frames, frequency offsets and noise are passed through every
    channel in `channels` ({name: None or dict}). Only h(n) differs between the versions.
    Order: SNR blocks, then class blocks (like the official dataset).
    Returns {name: iq (N, 2, L) float32}, y, snr."""
    L, sps, span, pad = cfg['L'], cfg['sps'], cfg['rrc_span'], cfg['pad']
    L_tot = L + 2 * pad
    snrs, C = cfg['snr_list'], len(MODS)
    N = n_per * C * len(snrs)
    out = {name: np.empty((N, 2, L), np.float32) for name in channels}
    y = np.empty(N, np.int64); snr_arr = np.empty(N, np.int64)
    pos = 0
    for si, snr in enumerate(snrs):
        for ci, mod in enumerate(MODS):
            rng = np.random.default_rng([seed, si, ci])
            s = make_clean(mod, n_per, L_tot, sps, span, cfg['beta_range'], cfg['fsk_h'], rng)
            nn_ = np.arange(L)[None, :]
            rot = np.exp(1j * (2 * np.pi * rng.uniform(*cfg['cfo_range'], (n_per, 1)) * nn_
                               + rng.uniform(0, 2 * np.pi, (n_per, 1))))          # e^{j(2 pi n df + theta0)}
            sigma2 = 10 ** (-snr / 10)                                              # unit signal power
            w = np.sqrt(sigma2 / 2) * (rng.normal(size=(n_per, L)) + 1j * rng.normal(size=(n_per, L)))
            for chi, (name, ch) in enumerate(channels.items()):
                rng_ch = np.random.default_rng([seed, si, ci, 1000 + chi])
                r = apply_channel(s, ch, rng_ch)[:, pad:pad + L] * rot + w          # eq. (1)
                out[name][pos:pos + n_per, 0] = r.real
                out[name][pos:pos + n_per, 1] = r.imag
            y[pos:pos + n_per] = ci; snr_arr[pos:pos + n_per] = snr
            pos += n_per
    return out, y, snr_arr


# ===================== 228 HANDCRAFTED FEATURES (HKDD paper, Sec. IV, eq. 3-23) =====================
def _set_partitions(elems):
    if not elems:
        yield []
        return
    first, rest = elems[0], elems[1:]
    for part in _set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]

_CUM_CACHE = {}
def _cumulant_terms(k, q):
    """Joint cumulant cum(r,..,r, r*,..,r*) (k-q plain, q conjugated) written as
    sum_coef * prod M_{n,m}, via the moment-cumulant (set partition) formula."""
    if (k, q) in _CUM_CACHE:
        return _CUM_CACHE[(k, q)]
    p = k - q; agg = defaultdict(int)
    for part in _set_partitions(list(range(k))):
        m = len(part)
        key = tuple(sorted((len(B), sum(1 for i in B if i >= p)) for B in part))
        agg[key] += (-1) ** (m - 1) * factorial(m - 1)
    terms = [(c, key) for key, c in agg.items() if c != 0]
    _CUM_CACHE[(k, q)] = terms
    return terms

M_LIST = [(2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1), (4, 2)] + [(6, q) for q in range(4)] + \
         [(8, q) for q in range(5)] + [(12, q) for q in range(7)] + [(16, q) for q in range(9)]   # 32
C_LIST = [(4, 0), (4, 1), (4, 2)] + [(6, q) for q in range(4)] + [(8, q) for q in range(5)]     # 12

def _stats52(r):
    """52 statistical features of a complex signal batch r (B, N): 32 moments, 12 cumulants, 8 normalised."""
    rp = [np.ones_like(r)]
    for _ in range(16):
        rp.append(rp[-1] * r)
    a2 = np.abs(r) ** 2
    ra2 = [np.ones_like(a2)]
    for _ in range(8):
        ra2.append(ra2[-1] * a2)
    cache = {}
    def M(n, m):                                     # M_{n,m} = E[r^(n-m) (r*)^m], eq. (15)
        if (n, m) not in cache:
            p = n - m
            v = rp[p - m] * ra2[m] if p >= m else np.conj(rp[m - p]) * ra2[p]
            cache[(n, m)] = v.mean(axis=1)
        return cache[(n, m)]
    def Cum(k, q):
        tot = 0
        for coef, key in _cumulant_terms(k, q):
            prod = coef
            for (size, nconj) in key:
                prod = prod * M(size, nconj)
            tot = tot + prod
        return tot
    eps = 1e-30
    feats = [np.abs(M(n, m)) for n, m in M_LIST]
    C = {kq: Cum(*kq) for kq in C_LIST + [(2, 1)]}
    feats += [np.abs(C[kq]) for kq in C_LIST]
    c42, c21 = np.abs(C[(4, 2)]) + eps, np.abs(C[(2, 1)]) + eps
    feats += [np.abs(C[(6, q)]) / c42 ** 3 for q in range(3)]       # eq. (17)
    feats += [np.abs(C[(8, q)]) / c42 ** 2 for q in range(4)]       # eq. (19)
    feats += [np.abs(C[(4, 2)]) / c21 ** 2]                         # eq. (18)
    return np.stack(feats, axis=1)

def _top3_peaks(S):
    """Three largest local maxima of each row of S (B, N), eq. (23)."""
    left, right = np.roll(S, 1, axis=1), np.roll(S, -1, axis=1)
    pk = np.where((S > left) & (S >= right), S, -np.inf)
    top = -np.sort(-pk, axis=1)[:, :3]
    return np.where(np.isfinite(top), top, S.max(axis=1, keepdims=True))

def _inst_spec(r):
    """20 features in the official order: K, P, gamma_max, s_aa, s_af, s_a, mu_a, mu_f, F^1..F^8 (3 each)."""
    N = r.shape[1]; eps = 1e-12
    a = np.abs(r); A = a / (a.mean(axis=1, keepdims=True) + eps) - 1                   # eq. (3)-(4)
    P = np.mod(np.angle(r), 2 * np.pi)                                                 # eq. (5)
    f = np.concatenate([np.zeros((r.shape[0], 1)), np.diff(P, axis=1)], axis=1)        # eq. (6)
    Fc = f - f.mean(axis=1, keepdims=True)                                             # eq. (7)
    z = (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, keepdims=True) + eps)
    K1 = ((np.abs(z) > 0.4) & (np.abs(z) < 0.8)).mean(axis=1)                          # eq. (8)-(9)
    s_a = np.sqrt(np.maximum((A ** 2).mean(1) - A.mean(1) ** 2, 0))                    # eq. (10)
    s_aa = np.sqrt(np.maximum((A ** 2).mean(1) - np.abs(A).mean(1) ** 2, 0))           # eq. (11)
    s_af = np.sqrt(np.maximum((Fc ** 2).mean(1) - np.abs(Fc).mean(1) ** 2, 0))         # eq. (12)
    mu_a = (A ** 4).mean(1) / ((A ** 2).mean(1) ** 2 + eps)                            # eq. (13)
    mu_f = (Fc ** 4).mean(1) / ((Fc ** 2).mean(1) ** 2 + eps)                          # eq. (14)
    g_max = (np.abs(np.fft.fft(A, axis=1)) ** 2).max(axis=1)                          # eq. (21)
    R2 = np.abs(np.fft.fft(r, axis=1)) ** 2
    PL, PU = R2[:, :N // 2].sum(1), R2[:, N // 2:].sum(1)
    Psym = (PL - PU) / (PL + PU + eps)                                                 # eq. (22)
    Fs = [_top3_peaks(10 * np.log10(np.abs(np.fft.fft(r ** i, axis=1)) + eps)) for i in (1, 2, 4, 8)]
    return np.column_stack([K1, Psym, g_max, s_aa, s_af, s_a, mu_a, mu_f] + Fs)

def extract_features(iq, power_norm=False, chunk=512, verbose=False):
    """iq: (N, 2, L) -> (N, 228) float32, same column order as the official 'Feature' array."""
    N = len(iq); out = np.empty((N, 228), np.float32)
    for s in range(0, N, chunk):
        r = iq[s:s + chunk, 0].astype(np.float64) + 1j * iq[s:s + chunk, 1].astype(np.float64)
        if power_norm:
            r = r / np.sqrt(np.mean(np.abs(r) ** 2, axis=1, keepdims=True))
        parts = [_inst_spec(r), _stats52(r)]
        for D in (2, 4, 8):                                     # z(n, D) = r(n) r*(n - D), eq. (20)
            parts.append(_stats52(r[:, D:] * np.conj(r[:, :-D])))
        out[s:s + chunk] = np.clip(np.nan_to_num(np.concatenate(parts, axis=1), nan=0.0, posinf=3e38, neginf=-3e38), -3e38, 3e38).astype(np.float32)
        if verbose and (s // chunk) % 50 == 0:
            print(f"  features {s + len(r):,}/{N:,}")
    return out

FEATURE_GROUPS = {
    'instantaneous': np.array([0, 3, 4, 5, 6, 7]),
    'spectral': np.array([1, 2] + list(range(8, 20))),
    'moments (all lags)': np.concatenate([20 + 52 * v + np.arange(32) for v in range(4)]),
    'cumulants (all lags)': np.concatenate([20 + 52 * v + np.arange(32, 52) for v in range(4)]),
}


# readable names for the 228 features (official column order)
FEATURE_NAMES = ['K', 'P', 'gamma_max', 'sigma_aa', 'sigma_af', 'sigma_a', 'mu_a', 'mu_f'] + \
                [f'F{j}^{i}' for i in (1, 2, 4, 8) for j in (1, 2, 3)]
for v in ['r', 'z2', 'z4', 'z8']:
    FEATURE_NAMES += [f'{v}:M{n},{m}' for n, m in M_LIST] + [f'{v}:C{k},{q}' for k, q in C_LIST] + \
                     [f'{v}:Cn6,{q}' for q in range(3)] + [f'{v}:Cn8,{q}' for q in range(4)] + [f'{v}:Cn4,2']
assert len(FEATURE_NAMES) == 228


# ===================== DATASET: generate IQ, load or compute features =====================
GEN_KEYS = ['L', 'sps', 'rrc_span', 'pad', 'beta_range', 'cfo_range', 'fsk_h', 'snr_list', 'channels', 'feature_power_norm']

def gen_sig(cfg, n_per, seed):
    """Same signature string as the notebook, so its saved feature files can be reused."""
    keep = {k: (tuple(cfg[k]) if k in ('beta_range', 'cfo_range') else cfg[k]) for k in GEN_KEYS}
    return json.dumps(keep | {'n_per': n_per, 'seed': seed}, sort_keys=True, default=str)

def normalize_iq(iq, chunk=50000):
    """Scale each frame to unit average power, in place."""
    for s in range(0, len(iq), chunk):
        x = iq[s:s + chunk]
        x /= (np.sqrt((x ** 2).sum(axis=1).mean(axis=1))[:, None, None] + 1e-8)
    return iq

def _find_cache(cfg, paths, split, sig):
    dirs = [os.path.join(paths['project_dir'], d) for d in paths.get('feature_cache_read', [])] + [paths['cache_dir']]
    for d in dirs:
        p = os.path.join(d, f'features_{split}.npz')
        if os.path.exists(p):
            try:
                if str(np.load(p)['sig']) == sig:
                    return p
            except Exception:
                pass
    return None

def build_split(cfg, paths, split):
    """Returns iq {channel: (N,2,L)}, ft {channel: (N,228)}, y, snr."""
    n_per, seed = (cfg['n_train_per'], cfg['train_seed']) if split == 'train' else (cfg['n_test_per'], cfg['test_seed'])
    t0 = time.time()
    iq, y, snr = generate_paired(cfg, n_per, seed, cfg['channels'])
    print(f"{split}: generated {len(y):,} frames x {len(iq)} channels in {time.time() - t0:.0f}s")
    sig = gen_sig(cfg, n_per, seed)
    found = _find_cache(cfg, paths, split, sig)
    if found:
        z = np.load(found); ft = {ch: z[ch] for ch in cfg['channels']}
        print(f"{split}: features loaded from {found}")
    else:
        ft = {}
        for ch in cfg['channels']:
            t0 = time.time(); ft[ch] = extract_features(iq[ch], power_norm=cfg['feature_power_norm'], verbose=True)
            print(f"{split}/{ch}: features in {time.time() - t0:.0f}s")
        os.makedirs(paths['cache_dir'], exist_ok=True)
        np.savez(os.path.join(paths['cache_dir'], f'features_{split}.npz'), sig=sig, **ft)
    if cfg['iq_normalize']:
        for ch in iq:
            normalize_iq(iq[ch])
    return iq, ft, y, snr

def random_train_split(cfg, paths, spec, features_only=False, name='random'):
    """Training frames (the SAME transmitted frames as the normal training set) through the randomised channel.
    Features are cached in cache_dir/features_train_<name>.npz. name='random' is the main randomised set;
    other names (e.g. 'random_noDoppler') are ablation variants with a modified spec."""
    n_per, seed = cfg['n_train_per'], cfg['train_seed']
    chans = {name: spec}
    sig = gen_sig(dict(cfg, channels=chans), n_per, seed)
    path = os.path.join(paths['cache_dir'], f'features_train_{name}.npz')
    cached = os.path.exists(path) and str(np.load(path)['sig']) == sig
    if features_only and cached:
        return None, np.load(path)[name]
    t0 = time.time()
    iq, _, _ = generate_paired(cfg, n_per, seed, chans)
    print(f"train/{name}: generated {len(iq[name]):,} frames in {time.time() - t0:.0f}s")
    if cached:
        ft = np.load(path)[name]; print(f"train/{name}: features loaded from", path)
    else:
        t0 = time.time(); ft = extract_features(iq[name], power_norm=cfg['feature_power_norm'], verbose=True)
        print(f"train/{name}: features in {time.time() - t0:.0f}s")
        os.makedirs(paths['cache_dir'], exist_ok=True)
        np.savez(path, sig=sig, **{name: ft})
    if cfg['iq_normalize']:
        normalize_iq(iq[name])
    return iq[name], ft


def generate_mixed(cfg, n_per, seed, channels, pick_seed=0):
    """Like generate_paired, but returns ONE set in which every frame goes through one channel of `channels`,
    chosen uniformly at random (same choice rule as train_arrays for 'mixed'). Same transmitted frames,
    offsets and noise as generate_paired, block by block, so memory stays at one dataset."""
    L, pad = cfg['L'], cfg['pad']
    names = list(channels); C, snrs = len(MODS), cfg['snr_list']
    N = n_per * C * len(snrs)
    pick = np.random.default_rng(pick_seed).integers(0, len(names), N)
    out = np.empty((N, 2, L), np.float32); pos = 0
    for si, snr in enumerate(snrs):
        for ci, mod in enumerate(MODS):
            rng = np.random.default_rng([seed, si, ci])
            s = make_clean(mod, n_per, L + 2 * pad, cfg['sps'], cfg['rrc_span'], cfg['beta_range'], cfg['fsk_h'], rng)
            nn_ = np.arange(L)[None, :]
            rot = np.exp(1j * (2 * np.pi * rng.uniform(*cfg['cfo_range'], (n_per, 1)) * nn_
                               + rng.uniform(0, 2 * np.pi, (n_per, 1))))
            sigma2 = 10 ** (-snr / 10)
            w = np.sqrt(sigma2 / 2) * (rng.normal(size=(n_per, L)) + 1j * rng.normal(size=(n_per, L)))
            blk = pick[pos:pos + n_per]
            for chi, name in enumerate(names):
                m = blk == chi
                if not m.any():
                    continue
                rng_ch = np.random.default_rng([seed, si, ci, 1000 + chi])
                r = apply_channel(s, channels[name], rng_ch)[:, pad:pad + L] * rot + w
                out[pos:pos + n_per][m, 0] = r[m].real; out[pos:pos + n_per][m, 1] = r[m].imag
            pos += n_per
    return out


def mixed_train_split(cfg, paths, name, channels, features_only=False):
    """Training frames through a custom mixed channel set (e.g. 'mixedplus' = seen channels + extra families).
    Features are cached in cache_dir/features_train_<name>.npz."""
    n_per, seed = cfg['n_train_per'], cfg['train_seed']
    sig = gen_sig(dict(cfg, channels=channels), n_per, seed) + '|mixed'
    path = os.path.join(paths['cache_dir'], f'features_train_{name}.npz')
    cached = os.path.exists(path) and str(np.load(path)['sig']) == sig
    if features_only and cached:
        return None, np.load(path)[name]
    t0 = time.time()
    iq = generate_mixed(cfg, n_per, seed, channels)
    print(f"train/{name}: generated {len(iq):,} frames over {len(channels)} channels in {time.time() - t0:.0f}s")
    if cached:
        ft = np.load(path)[name]; print(f"train/{name}: features loaded from", path)
    else:
        t0 = time.time(); ft = extract_features(iq, power_norm=cfg['feature_power_norm'], verbose=True)
        print(f"train/{name}: features in {time.time() - t0:.0f}s")
        os.makedirs(paths['cache_dir'], exist_ok=True)
        np.savez(path, sig=sig, **{name: ft})
    if cfg['iq_normalize']:
        normalize_iq(iq)
    return iq, ft


def load_dataset(cfg, paths, random_spec=None, extra_train=None):
    """extra_train: {name: ('random', spec) or ('mixed', channels)} for additional training-only sets."""
    tr = build_split(cfg, paths, 'train')
    te = build_split(cfg, paths, 'test')
    data = dict(train=dict(zip(['iq', 'ft', 'y', 'snr'], tr)), test=dict(zip(['iq', 'ft', 'y', 'snr'], te)))
    if random_spec:                                     # extra training-only channel 'random'
        iq_r, ft_r = random_train_split(cfg, paths, random_spec)
        data['train']['iq']['random'] = iq_r; data['train']['ft']['random'] = ft_r
    for name, (kind, spec) in (extra_train or {}).items():
        if kind == 'random':
            iq_r, ft_r = random_train_split(cfg, paths, spec, name=name)
        else:
            iq_r, ft_r = mixed_train_split(cfg, paths, name, spec)
        data['train']['iq'][name] = iq_r; data['train']['ft'][name] = ft_r
    return data


class FeatureScaler:
    """Signed log, then z-score. Fitted on training data only."""
    def __init__(self, signed_log=True): self.signed_log = signed_log
    def _t(self, x):
        x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=1e30, neginf=-1e30)
        return np.sign(x) * np.log1p(np.abs(x)) if self.signed_log else x
    def fit(self, x):
        t = self._t(x); self.mu, self.sd = t.mean(0), t.std(0) + 1e-6; return self
    def transform(self, x): return ((self._t(x) - self.mu) / self.sd).astype(np.float32)


def train_arrays(data, cfg, train_ch, rng_seed=0):
    """IQ and features for one training channel, or 'mixed' (one random channel per frame)."""
    IQ, FT = data['train']['iq'], data['train']['ft']
    if train_ch != 'mixed':
        return IQ[train_ch], FT[train_ch]
    chs = list(cfg['channels'])
    n = len(data['train']['y'])
    pick = np.random.default_rng(rng_seed).integers(0, len(chs), n)
    iq = np.empty_like(IQ[chs[0]]); ft = np.empty_like(FT[chs[0]])
    for i, ch in enumerate(chs):
        m = pick == i; iq[m] = IQ[ch][m]; ft[m] = FT[ch][m]
    return iq, ft


def fewshot_idx(y, snr, k, seed=0):
    """k training frames per class per SNR."""
    rng = np.random.default_rng(seed); out = []
    for s in np.unique(snr):
        for c in np.unique(y):
            pool = np.where((y == c) & (snr == s))[0]
            out.append(rng.choice(pool, min(k, len(pool)), replace=False))
    return np.sort(np.concatenate(out))


def feature_subset(spec, cfg, paths):
    """'all' -> None; 'pruned' -> the B2 subset; a path -> keep_idx from that JSON; a list -> as given."""
    if spec in (None, 'all'):
        return None
    if isinstance(spec, list):
        return np.asarray(spec, int)
    p = os.path.join(paths['project_dir'], paths['pruned_subset']) if spec == 'pruned' else spec
    return np.asarray(json.load(open(p))['keep_idx'], int)
