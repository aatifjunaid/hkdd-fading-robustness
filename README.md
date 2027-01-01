# Beyond Ideal Channels: Fading Robustness and Feature Analysis of Hybrid AMC

This is the code for our B.Tech project (Department of ECE, NSUT, guided by Dr. Naveen Jaglan). We take HKDD, the hybrid
knowledge-data-driven modulation classifier of Zheng et al. (IEEE TCCN, 2023), and ask a simple question: what happens to it
once the channel stops being ideal?

The short answer is that it breaks, and this repository contains everything we used to find out why and how to fix it.
Every number in the paper can be regenerated from the code here.

**Team:** Nikhil Arya, Athang Patil, Aatif Junaid

## What we found, in brief

- Trained on an ideal channel, HKDD drops from 92% to 30% accuracy (SNR >= 0 dB) under three-path Rayleigh fading.
- Training on a fixed mix of five channels brings it back to about 66% on those channels, but it still struggles on channels
  it has not seen (43-52% with longer delays or Doppler).
- Giving every training frame its own random channel (random echoes, line-of-sight strength and Doppler) helps a lot:
  +13 to +22 points under unseen and faster Doppler, for about 3 points on easy channels.
- A closed-form analysis of the fourth-order cumulant explains the pattern: echoes *merge* the classes, Doppler *shifts* them.
  Shifts can be learned from diverse training data; merging cannot, which is why long delay spread is still unsolved.
- An ablation confirms this: remove Doppler from the random training and the Doppler gain disappears; shorten the delays and
  the delay gain disappears.
- With randomised training, HKDD beats two re-implemented IEEE baselines (MCLDNN, PET-CGDNN) while using 13-75x fewer operations.

All channels, including the 3GPP EPA/EVA/ETU profiles, are simulated. We have not tested on real radio hardware.

## What is in here

| File | What it does |
|---|---|
| `config.yaml` | every setting in one place: data, channels, models, training recipes and the list of experiments |
| `data.py` | signal generator (12 modulations, 512 samples), fading channels, the 228 handcrafted features, dataset loading |
| `models.py` | CNNIQ, DNNTF, HKDD, TF-HKDD, TFIQ, and our re-implementations of MCLDNN and PET-CGDNN |
| `train.py` | training (it can resume after a disconnect), evaluation, saving results |
| `run_all.py` | runs experiments over models and seeds and writes the summary tables |
| `evaluate_unseen.py` | tests trained models on channels they never saw (unseen, harsh and 3GPP sets), no retraining |
| `make_figures.py` | builds the figures and markdown tables used in the paper |
| `validate_rml.py` | checks our MCLDNN and PET-CGDNN against their published accuracy on RML2016.10a |
| `analysis/` | the theory checks and the script that rebuilds every results table and significance test (see below) |

## Setup

We ran everything on Google Colab with a T4 GPU. Locally you need Python 3.10+ and:

```
pip install -r requirements.txt
```

In Colab, start each session with:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/HKDD_project/btp
!python run_all.py --list          # shows what will run
```

Before a long run, do a two-minute check on tiny data (results go to a separate `results_quick` folder):

```python
!python run_all.py --quick --only E1 --models HKDD
```

Finished runs are skipped automatically, and a run cut off by a Colab disconnect resumes from its last epoch, so you can
simply re-run the same command.

## Reproducing the paper

The experiment names in `config.yaml` map to the paper like this:

| Experiment | Training data | What it is for | Seeds |
|---|---|---|---|
| `E1` | ideal channel | the original HKDD setting, and its collapse under fading | 42-44 |
| `E3` | mixed (5 fixed channels) | mixed-channel training | 42-46 for HKDD, 42-44 otherwise |
| `R1` | randomised channels | our main training scheme | 42-46 for HKDD, 42-44 otherwise |
| `L3`, `L4` | mixed | TF-HKDD with 228 and 144 features | 42-44 |
| `B4` | mixed | TFIQ (Transformer on I/Q only) | 42-44 |
| `F20` | mixed, randomised | HKDD and DNNTF with only 20 features | 42-44 |
| `E3p`, `R1p` | mixed, randomised | fair comparison: HKDD, MCLDNN and PET-CGDNN under one common recipe | 42-46 |
| `T1`, `T2` | mixed, randomised | learning-rate check for the baselines (5e-4 and 3e-3) | 42-44 for the selected rate |
| `A1`, `A2`, `A3` | randomised, one part removed | ablation: no Doppler, no line of sight, delays limited to 8 samples | 42-44 |
| `M1` | mixed+ (8 fixed channels) | a larger discrete mix with Doppler and long delays, compared with randomisation | 42-44 |

Training (run one line per Colab session if time is tight):

```python
!python run_all.py --only E1 E3 L3 L4 B4 F20 --seeds 42 43 44
!python run_all.py --only R1 --seeds 42 43 44
!python run_all.py --only E3 R1 --models HKDD --seeds 45 46
!python run_all.py --only E3p R1p --seeds 42 43 44 45 46
!python run_all.py --only A1 A2 A3 M1 --seeds 42 43 44
!python run_all.py --only T1 T2 --seeds 42
!python analysis/select_lr.py
!python run_all.py --only T1 --models MCLDNN --seeds 43 44
!python run_all.py --only T2 --models PETCGDNN --seeds 43 44
```

Testing on channels the models never trained on:

```python
!python evaluate_unseen.py --only E1 E3 L4 R1 E3p R1p A1 A2 A3 M1 T1 T2
!python evaluate_unseen.py --set harsh_channels --only E1 E3 L4 R1 E3p R1p A1 A2 A3 M1 T1 T2
!python evaluate_unseen.py --set tdl_channels --only E1 E3 R1 E3p R1p A1 A2 A3 M1 T1 T2
```

Figures and tables:

```python
!python make_figures.py
!python analysis/paper_tables.py --results /content/drive/MyDrive/HKDD_project/btp/results
```

`paper_tables.py` prints every mean and standard deviation in the paper's result tables, plus all the Welch t-tests with
Holm correction. It only reads the summary CSVs, so it needs no GPU.

Baseline check on RML2016.10a: download the dataset from DeepSig (free sign-up), put `RML2016.10a_dict.pkl` in
`HKDD_project/data/`, then run `!python validate_rml.py --seeds 42 43 44`.

## The analysis scripts

These check the theory in Section IV of the paper. They need only NumPy, SciPy and pandas, no GPU. Run them from the main
folder, next to `data.py` and `config.yaml` (copy them there first if you run them in Colab).

| Script | What it checks |
|---|---|
| `exact_cumulant.py` | predicted vs simulated cumulant on all 15 test channels, QPSK and 16-QAM |
| `moment_check.py` | the proposition itself: expected frame moments for a fixed channel, by Monte Carlo |
| `cumulant_terms.py` | splits the cumulant into its shrinkage, power-variation and finite-frame parts |
| `tdl_descriptors.py` | delay spread, coherence time and predicted cumulant for the 3GPP channels |
| `snr_outage_check.py` | that the SNR is what we say it is, and the outage probability under flat fading |
| `validate_theory.py`, `coverage.py`, `figcov.py`, `rho_clarke.py` | channel statistics, feature coverage and the Doppler figure |
| `make_tdl_channels.py` | converts the 3GPP TS 36.104 profiles into the integer-sample channels in `config.yaml` |
| `select_lr.py` | picks the best learning rate for each baseline from the validation accuracy |

## Where the results go

Everything is written to `HKDD_project/btp/results/`, one folder per run, named `<exp>__train-<channel>__<model>__seed<s>/`:

- `result.json`: accuracy per SNR for each test channel, confusion matrices, training history
- `result_unseen.json`, `result_harsh.json`, `result_tdl.json`: the same for the unseen, harsh and 3GPP channels
- `predictions.npz` and `model.pt`: predictions and trained weights

The summaries are `summary_mean_std.csv`, `summary_unseen_mean_std.csv`, `summary_harsh_mean_std.csv` and
`summary_tdl_mean_std.csv` (mean and standard deviation over seeds). These are what the paper's tables come from.

## Things worth knowing

- Keep the channel order in `config.yaml` as it is. The random streams depend on it, and changing it changes the data.
- Features are computed once and cached (in `gap1_generated` or `btp/cache`). The first run of a new training set takes
  10-20 minutes of CPU time before training starts.
- The random training channels deliberately stay away from the test channels: at most 14-sample delays, K between 2 and 6,
  and Doppler up to 6e-4, while the unseen tests use K = 1 and 10, longer delays and Doppler 1e-3.
- The 3GPP profiles are converted to whole-sample delays at an assumed 5 MHz (and 1 MHz for ETU). Taps that land on the same
  sample are merged.
- We also tried a third baseline, LSTM2 (Rajendran et al., 2018), but on 512-sample frames it never learned beyond chance,
  so it is not in the paper.
- MCLDNN does not train at all with a learning rate of 3e-3. That is expected, not a bug.

## How this was built

We used Claude (Anthropic) as an AI assistant to help write the simulation, training and analysis code and to draft the
paper. We designed the study, ran every experiment and script ourselves, and checked the reported numbers against our own
logs. The paper's acknowledgment says the same.

## Reference

The model we study:

> S. Zheng, X. Zhou, L. Zhang, P. Qi, K. Qiu, J. Zhu, and X. Yang, "Toward next-generation signal intelligence: A hybrid
> knowledge and data-driven deep learning framework for radio signal classification," *IEEE Trans. Cogn. Commun. Netw.*,
> vol. 9, no. 3, pp. 564-579, 2023.

If you use this code, please cite that paper and our report.
