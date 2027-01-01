"""Frame-level fading statistics rho_alpha and |gamma_alpha|^2 (Proposition 3) for the Clarke
sum-of-sinusoids model with M = 16 paths and L = 512 samples, as used in Fig. (Doppler analysis)."""
import numpy as np
rng = np.random.default_rng(0); L, M = 512, 16; n = np.arange(L)
def stats(fd, K=None, trials=4000):
    out = []
    for _ in range(trials):
        th = rng.uniform(0, 2*np.pi, M); ph = rng.uniform(0, 2*np.pi, M)
        a = np.exp(1j*(2*np.pi*fd*np.cos(th)[:, None]*n + ph[:, None])).sum(0)/np.sqrt(M)
        if K is not None:   # static line of sight, as in data.py
            a = np.sqrt(K/(K+1))*np.exp(1j*rng.uniform(0, 2*np.pi)) + np.sqrt(1/(K+1))*a
        p = abs(a)**2
        out.append((np.mean(p**2)/np.mean(p)**2, abs(np.mean(a**2)/np.mean(p))**2))
    return np.mean(out, 0)
for fd in [0, 2e-4, 6e-4, 1e-3, 2e-3]:
    print(fd, "Rayleigh rho, |g|^2 =", stats(fd), " Rician K=4:", stats(fd, K=4.0))
