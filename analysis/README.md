# Analysis scripts

Run from the code folder (next to data.py and config.yaml). No GPU or PyTorch needed; NumPy, SciPy,
pandas and Matplotlib only. Every number in Section IV and in the result tables comes from these scripts
or from the result files written by run_all.py / evaluate_unseen.py.

Theory (Section IV)
- exact_cumulant.py   : Proposition 4 vs simulation, Table "exact prediction vs simulation" -> exact_cumulant_results.csv
- moment_check.py     : direct Monte Carlo check of Proposition 4 (expected moments for a fixed channel) and the
                        gap between E[frame C42~] and C42-bar
- cumulant_terms.py   : shrinkage / power-variation / finite-frame terms of Eq. (18), Table "terms"
- tdl_descriptors.py  : delay spread, ISI span, L/Tc and predicted/simulated cumulant ratio of the 3GPP channels
- snr_outage_check.py : SNR convention, received power and flat-fading outage vs Proposition 5 -> snr_outage_results.csv
- validate_theory.py  : E[kappa] values of Proposition 2 and the channel-statistics table
- coverage.py, figcov.py : feature coverage of training vs test channels and its figure
- rho_clarke.py       : frame-level fading statistics rho_alpha, |gamma_alpha|^2 (Doppler figure)

Channels and training
- make_tdl_channels.py : converts 3GPP TS 36.104 EPA/EVA/ETU profiles to the tdl_channels entries of config.yaml
- select_lr.py         : learning-rate check (best validation accuracy per initial learning rate)

Results (Section V)
- paper_tables.py --results <results folder> : every mean +- std in the result tables, the gains of randomised
  over mixed training, and all Welch t-tests with Holm-Bonferroni correction (reads summary_*mean_std.csv)
