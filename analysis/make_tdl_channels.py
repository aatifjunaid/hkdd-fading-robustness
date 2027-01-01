"""Converts the 3GPP E-UTRA multipath profiles EPA, EVA and ETU (3GPP TS 36.104, Annex B.2) to the
integer-sample tapped-delay-line format of config.yaml, for an assumed sample rate fs.
Taps that round to the same sample are merged by adding their (linear) powers, which is exact for
independent Rayleigh taps. Doppler is normalised to the sample rate: fd = f_Doppler / fs."""
import numpy as np
PROFILES = {  # delays (ns), relative powers (dB)
    'EPA': ([0, 30, 70, 90, 110, 190, 410], [0.0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8]),
    'EVA': ([0, 30, 150, 310, 370, 710, 1090, 1730, 2510], [0.0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9]),
    'ETU': ([0, 50, 120, 200, 230, 500, 1600, 2300, 5000], [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -3.0, -5.0, -7.0]),
}
def to_samples(name, fs, f_dopp):
    d_ns, p_db = PROFILES[name]
    d = np.rint(np.asarray(d_ns) * 1e-9 * fs).astype(int); p = 10 ** (np.asarray(p_db) / 10)
    out = {}
    for di, pi in zip(d, p): out[int(di)] = out.get(int(di), 0.0) + pi
    delays = sorted(out); pw = np.array([out[k] for k in delays]); pdb = 10 * np.log10(pw / pw.max())
    return {'delays': delays, 'powers_db': [round(float(x), 2) for x in pdb], 'K': None, 'fd': float(f_dopp / fs)}
CASES = [('EPA5_5MHz', 'EPA', 5e6, 5.0), ('EVA70_5MHz', 'EVA', 5e6, 70.0), ('ETU300_5MHz', 'ETU', 5e6, 300.0),
         ('ETU300_1MHz', 'ETU', 1e6, 300.0)]
if __name__ == '__main__':
    print("tdl_channels:")
    for tag, prof, fs, fdop in CASES:
        c = to_samples(prof, fs, fdop)
        print(f"  {tag}: {{delays: {c['delays']}, powers_db: {c['powers_db']}, K: null, fd: {c['fd']:.2e}}}")
