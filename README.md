# Acute-stroke motor-imagery EEG: leakage-free LOSO benchmarks

Reproducible code for decoding left/right motor imagery from 50 acute-stroke patients. This repository intentionally excludes EDF, NPZ, outputs, notebooks, and credentials.

## Included

- `preprocessing/convert_edf_to_npz.py`: P0 converter; only EEG channels, four-second MI event (`value=2`), 128 Hz NPZ; never fabricates data.
- `preprocessing/convert_edf_to_npz_p1_ica.py`: P1 ICA sensitivity converter and audit JSON; it is not MARA/ICLabel.
- `src/`: nested-LOSO tangent logistic regression, CSP-LDA, FBCSP-SVM, MDM, P2 FgMDM and P3 TWFB+FgMDM.

## Setup and preprocessing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python preprocessing/convert_edf_to_npz.py --root ../21679035 --output data/processed/acute_stroke_epochs.npz
python preprocessing/convert_edf_to_npz_p1_ica.py --root ../21679035 --output data/processed/acute_stroke_epochs_p1_ica.npz --audit-output results/p1_ica_audit.json
```

Obtain the public Figshare data independently. Do not commit raw EDF, processed NPZ, or patient metadata.

## P2: FgMDM

```bash
MPLCONFIGDIR="$PWD/.cache/matplotlib" EEG_DATASET_PATH="$PWD/data/processed/acute_stroke_epochs_p1_ica.npz" EEG_CONDITIONS="anatomical_left_right_fgmdm_loso" EEG_SEEDS="1001" EEG_TIME_BUDGET_SECONDS="7200" EEG_OUTPUT_PATH="$PWD/results/p2_fgmdm_p1_a_seed1001.json" python src/main.py
```

FgMDM is FGDA + Riemannian minimum-distance-to-mean, not SVM.

## P3: compact TWFB + FgMDM

```bash
MPLCONFIGDIR="$PWD/.cache/matplotlib" EEG_DATASET_PATH="$PWD/data/processed/acute_stroke_epochs_p1_ica.npz" EEG_CONDITIONS="anatomical_left_right_twfb_fgmdm_loso" EEG_SEEDS="1001" EEG_TIME_BUDGET_SECONDS="21600" EEG_CHECKPOINT_PATH="$PWD/results/p3_fgmdm_p1_a_seed1001.checkpoint.json" EEG_OUTPUT_PATH="$PWD/results/p3_twfb_fgmdm_p1_a_seed1001.json" python src/main.py
```

P3 selects one of seven one-second windows and five 8--30 Hz sub-bands only in grouped inner CV, then fits FgMDM on all outer-train subjects. It is inspired by TWFB+DGFMDM in Liu et al., **not an exact reproduction** because the paper does not disclose all DGF/local tangent-space details.

The local thesis runner at `runs/eeg-thesis/stage-10/experiment/` additionally supports `EEG_CHECKPOINT_PATH`: it writes an atomic checkpoint after every held-out subject and resumes only when the condition, seed, dataset hash, sampling rate and relevant TWFB configuration match. A checkpoint with fewer than 50 subjects is a temporary state, not a benchmark result. Copy the updated runner files before publishing this option.

## Integrity rules

- Outer held-out patient is never used for preprocessing, model fitting, or P3 selection.
- Inner splits are grouped by patient.
- Invalid folds invalidate the aggregate.
- Use subject-macro balanced accuracy; do not compare directly with within-subject trial-split results.
