# BTP: Beyond Ideal Channels (HKDD and TF-HKDD)

All experiments run from one config (`config.yaml`) and one command, with fixed seeds.

## Files
| File | What it holds |
|---|---|
| `config.yaml` | every setting: data, channels, models, training recipes, experiment list |
| `data.py` | signal generator, fading channels, 228 features, dataset loading |
| `models.py` | CNNIQ, DNNTF, HKDD, HKDD_noatt, TFHKDD, TFIQ |
| `train.py` | training (with resume), evaluation, saving |
| `run_all.py` | loops over experiments, models and seeds; writes summary tables |

## Run in Colab (T4 GPU)
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/HKDD_project/btp
!python run_all.py --list                                # what will run
!python run_all.py --quick --only E1 --models HKDD       # pipeline check, ~2 min
!python run_all.py --only E1 --models HKDD --epochs 1    # full data, 1 epoch
!python run_all.py --seeds 42 43 44                      # the real runs
```
Finished runs are skipped. A run cut off by a disconnect resumes from its last epoch.

## Outputs (`HKDD_project/btp/results/`)
One folder per run, named `<exp>__train-<channel>__<model>__seed<s>/`:
- `result.json`: accuracy per SNR for each test channel, branch-head accuracy and attention weights (HKDD models), confusion matrix for every SNR, training history
- `predictions.npz`: true labels, SNR, and predictions for each test channel
- `model.pt`: trained weights
- `accuracy.png`, `confusion_6dB.png`

Summary tables: `summary_all_runs.csv` (one row per run and test channel) and `summary_mean_std.csv` (mean ± std over seeds).

## Randomised-channel training (R1)
`train: random` gives every training frame its own random channel (`random_channel` in `config.yaml`). Its ranges exclude the unseen test channels (K = 10, Doppler 0.001, delays up to 20 samples), so the unseen test stays honest.
```python
!python run_all.py --only R1 --seeds 42 43 44
```

## IEEE baselines
`models.py` also holds three published IQ-only models, re-implemented from their papers / official code:
MCLDNN (Xu et al., IEEE Wireless Communications Letters 2020), PET-CGDNN (Zhang et al., IEEE Communications Letters 2021)
and LSTM2 (Rajendran et al., IEEE Trans. Cognitive Communications and Networking 2018). They use one common recipe
(`ieee`: Adam, lr 1e-3, same schedule) and run on exactly the same data and channels as our models. LSTM2 is excluded from the runs: on 512-sample frames its loss stayed at ln 12 (chance) for 3 full epochs.
```python
!python run_all.py --quick --only E3 --models MCLDNN PETCGDNN LSTM2                  # 2-minute check
!python run_all.py --only E3 R1 --models MCLDNN PETCGDNN --seeds 42 43 44
```

## Fair comparison (same long-training recipe for every model)
The `plateau` recipe halves the learning rate after 5 epochs without validation improvement and stops after 15,
up to 100 epochs. HKDD, MCLDNN and PET-CGDNN are all trained with it (experiments `E3p` mixed, `R1p` randomised),
so no model is under-trained by a fixed schedule.
```python
!python run_all.py --only E3p R1p --seeds 42 43 44
```
Outputs `table_fair_comparison.md` and `fig8_fair_comparison.png`.

## Validating the IEEE re-implementations on RML2016.10a
Download RML2016.10a from DeepSig (free sign-up), extract `RML2016.10a_dict.pkl`, put it in `HKDD_project/data/`, then
```python
!python validate_rml.py --seeds 42 43 44
```
Trains PET-CGDNN and MCLDNN on their own dataset (6:2:2 split per class and SNR, plateau recipe) and prints our
accuracy next to the published one (`results/rml2016/table_rml2016_validation.md`).

## Unseen-channel test (no retraining)
```python
!python evaluate_unseen.py --only E1 E3 L3 L4
```
Loads each trained model and tests it on the `unseen_channels` in `config.yaml` (different Rician K, longer delay spread, Doppler). Writes `result_unseen.json` per run and `summary_unseen_mean_std.csv`.

Harsher channels (Doppler 0.002, delays up to 30 samples): `!python evaluate_unseen.py --set harsh_channels` → `result_harsh.json`, `summary_harsh_mean_std.csv`, `fig6_harsh.png`.

## Report figures and tables
```python
!python make_figures.py
```
Builds the ladder chart, the unseen-channel chart, accuracy vs SNR, branch heads and confusion matrices at 6 dB, plus `table_seen.md` and `table_unseen.md`, in `btp/results/figures/`.

## Notes
- Features are read from the notebooks' cache (`gap1_generated`) when the data settings match; otherwise they are computed once and saved to `btp/cache`.
- Keep the channel order in `config.yaml`: the random streams depend on it.
- The ladder: L0 = E1 HKDD, L1 = E3 HKDD, then L2, L3, L4.
- `features: pruned` uses the 144 features chosen in B2 (`results_gap1/tfhkdd_feature_subset.json`).
