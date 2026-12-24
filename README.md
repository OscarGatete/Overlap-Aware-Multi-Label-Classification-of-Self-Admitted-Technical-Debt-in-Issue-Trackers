# Multi-Label Classification of Self-Admitted Technical Debt in Issue Trackers

Code and saved predictions for the study *Overlap-Aware Multi-Label Classification of
Self-Admitted Technical Debt in Issue Trackers: A Leave-One-Project-Out Study*.

**Authors:** Oscar Mbyayingabo Gatete, Jean De La Croix Ntivuguruzwa,
Enan Nyesheja Muhire and Tohari Ahmad

## Contents

| Path | Description |
|---|---|
| `td_experiment_mod.py` | Data preparation, training and evaluation |
| `reproduce_tables.py` | Results per debt type and on single-label issues |
| `runs/preds/lopo_<project>/` | Validation and test predictions for each held-out project |
| `requirements.txt` | Python packages |

## Data

We use `satd-dataset-issues.csv` by Li et al., commit `df412d8`, from
<https://github.com/yikun-li/satd-different-sources-data> (MIT License).
Download it into the root of this repository.

The study uses 4,199 issues from seven projects (camel, chromium, gerrit, hadoop, hbase,
impala, thrift) and eight debt types: architecture, build, code, defect, design,
documentation, requirement and test.

## Setup

The experiments used Python 3.13.16 on a single NVIDIA T4 GPU.

```bash
pip install -r requirements.txt
python td_experiment_mod.py prepare-satd --raw satd-dataset-issues.csv
```

The second command writes `runs/prepared.pkl`. It needs the `distilroberta-base`
tokenizer, which is downloaded from Hugging Face.

## Reproduce the results from the saved predictions

No GPU training is needed.

```bash
python td_experiment_mod.py lopo-evaluate   # pooled results and H1 bootstrap
python reproduce_tables.py                  # per-type and single-label results
```

`lopo-evaluate` writes `runs/results_lopo.json` and two tables in `runs/tables/`.
Its standard deviations are population values; the paper reports sample standard
deviations, which are slightly larger. The means are the same.

## Train the models again

Training skips runs whose predictions already exist. Add `--overwrite` to replace them.

```bash
python td_experiment_mod.py train --split lopo --models shared,shared_noweight,softmax --seeds 42,123,2024
python td_experiment_mod.py train --split lopo --models binary --seeds 42
python td_experiment_mod.py train --split lopo --models svm --seeds 0
```

Retrained neural models may give slightly different scores.

## Scope

The script also contains stages for explanation experiments and a GPT-4o baseline.
These are not part of the results in the paper.
