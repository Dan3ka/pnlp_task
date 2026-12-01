# MEG word decoding — PNPL 2026 Broad track

Decoding which of 50 words a person hears from 1-second MEG windows (306 sensors, 250 Hz),
on the Broad (cross-subject) track of the [PNPL 2026 / LibriBrain100 competition](https://neural-processing-lab.github.io/2025-libribrain-competition/editions/2026/).

- **Metric:** BAcc@10 — top-10 balanced accuracy over 50 words. Chance ≈ 0.20.
- **Reference scores (organisers):** MEG-XL 0.430, d'Ascoli et al. (2025) 0.331.
- **Rule for this project:** models see only the brain signal. Timing metadata
  (`onset_s`, `word_onsets_s`, `shuffle_seed`) is never used, to avoid the timing
  shortcut reported by the organisers.

## Approach

| Step | Method | Status |
|---|---|---|
| 1 | Per-subject z-scoring → time-binned amplitudes (306 × 10) → PCA → logistic regression (`baseline.py`) | in progress |
| 2 | Tuning: number of time bins, PCA size, regularisation C; shrinkage LDA as an alternative classifier | planned |
| 3 | Control tests: shuffled labels, timing-only model | planned |
| 4 | Riemannian baseline (covariance → tangent space → logistic regression) | planned |

Only classical machine learning is used (scikit-learn); PyTorch is needed only by the `pnpl` data loader.

## Results

| Date | Model | Subjects | Test BAcc@10 | Kaggle (late sub) |
|---|---|---|---|---|
| | | | | |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python baseline.py --synthetic                  # sanity check, no download
python baseline.py --subjects 1-8               # train + evaluate
python baseline.py --subjects 1-8 --submit      # + Kaggle submission CSV
```

Experiments (features are read once and cached, then models are compared in minutes):

```bash
python experiments.py cache --subjects 1-32     # ~1 hour, once
python experiments.py run                       # grid: bins x model x PCA x C -> results/experiments.csv
python experiments.py run --shuffle-labels      # control: should give ~0.20
python experiments.py submit --bins 10 --model logreg --pca 256 --C 0.01
```

Data is downloaded automatically from Hugging Face into `data/` (not committed).