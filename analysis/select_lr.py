"""select_lr.py - learning-rate check for the IEEE baselines (reviewer point 5).
Reads the seed-42 runs of the plateau recipe at lr 5e-4 (T1), 1e-3 (E3p / R1p) and 3e-3 (T2) and reports,
per model and training scheme, the best VALIDATION accuracy (in-distribution; test channels are not used),
so the learning rate is chosen without looking at the test results.

  python select_lr.py
"""
import os, json, glob, yaml
y = yaml.safe_load(open('config.yaml')); root = y['paths']['project_dir']
res_dir = os.path.join(root, y['paths']['results_dir'])
LR = {'T1': 5e-4, 'E3p': 1e-3, 'R1p': 1e-3, 'T2': 3e-3}
rows = {}
for f in glob.glob(os.path.join(res_dir, '*', 'result.json')):
    r = json.load(open(f))
    if r['exp'] not in LR or r['seed'] != 42 or r['model'] not in ('MCLDNN', 'PETCGDNN'):
        continue
    best_val = max(h['val_acc'] for h in r['history'])
    rows.setdefault((r['model'], r['train']), []).append((LR[r['exp']], best_val, len(r['history'])))
print(f"{'model':10s} {'train':8s}  lr -> best val accuracy (epochs)")
for (m, t), v in sorted(rows.items()):
    v.sort(); best = max(v, key=lambda x: x[1])
    s = '   '.join(f"{lr:.0e}: {va:.4f} ({ep})" for lr, va, ep in v)
    print(f"{m:10s} {t:8s}  {s}   -> best lr {best[0]:.0e}" + ("" if len(v) == 3 else "   (missing runs)"))
print("\nIf the best lr is 1e-3 for every row, the fair-comparison runs (E3p/R1p) already used the best lr.\n"
      "Otherwise, run the winning recipe for seeds 43 44 as well, e.g.:\n"
      "  python run_all.py --only T2 --models PETCGDNN --seeds 43 44")
