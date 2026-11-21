# bio-fcgr-pfcgr

## Pipeline order


| # | Step                                                                                                                                  | Code                                    | Output                                                                                                             |
| --- | --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 1 | Split into yearly phases (QC, dedup, near-duplicate clustering, 70/15/15 by cluster, 5,000/clade train cap, 1,000/clade val+test cap) | `src/splitting.py`                      | `data/stages/{phase}_{split}.csv.zst`, `data/stages/sequences.fasta.zst`                                           |
| 2 | Encode FCGR (1 channel) and PFCGR (5 channels), k=6, 64×64                                                                           | `src/encode.py`, `src/data/encoding.py` | `data/encoded/raw/{phase}_{split}_{fcgr,pfcgr}.npy`                                                                |
| 3 | Scale: counts ÷ valid k-mers, positions ÷ genome length, standardise with first-phase train statistics                              | `src/scaling.py`                        | `data/encoded/scaled/{phase}_{split}_{fcgr,pfcgr}.npy`, `{fcgr,pfcgr}_scaler.json`                                 |
| 4 | CB-loss beta grid search per encoding on the 2020 stage, toy CNN                                                                      | `src/tuning/`                           | `data/tuning/cb_tune.json`                                                                                         |
| 5 | Hyperparameter search per architecture x encoding on the 2020 stage (Optuna TPE)                                                      | `src/tuning/hpo_tune.py`                | `meta/hpo/hpo.db` or Neon Postgres (Optuna storage), `meta/hpo_{model}.json`, `meta/weights/{model}_{encoding}.pt` |
| 6 | Joint, fine-tuning and continual (replay) runs                                                                                        | `src/model/` (architectures), TODO      |                                                                                                                    |
| 7 | Evaluation and statistics                                                                                                             | TODO                                    |                                                                                                                    |

Optional: `--plots` writes clade-mean overviews and per-genome 64×64 PNGs to `docs/images/encodings/{phase}_{split}/`.

## Running

```bash
uv sync
uv run python main.py --max-per-clade 20 --plots   # small run on the Nextstrain open 100k subset
uv run python main.py --dataset open               # full Nextstrain open snapshot (~2.2 GB download)
uv run python main.py --metadata m.tsv.zst --fasta s.fasta.zst   # any Nextstrain-format dataset
uv run python main.py --max-val-test 0             # disable the 1,000/clade val+test cap
uv run python main.py --steps encode scale         # rerun later steps on existing manifests
uv run python main.py --steps cb                   # CB-loss grid search with defaults (override via src/config.py)
uv run python main.py --steps hpo --models vits    # Bayesian HPO (Optuna TPE) for one architecture, override via --trials/--models
uv run python main.py --steps hpo --hf-repo <you>/fcgr-ckpt   # +HF_TOKEN: checkpoint weights to the Hub mid-trial
uv run python src/monitor/dashboard.py             # dashboard over the local HPO studies (meta/hpo/hpo.db)
uv run pytest
```

 Array layout


| Array | Shape (B, C, H, W) | Channels                                                      |
| ------- | -------------------- | --------------------------------------------------------------- |
| FCGR  | (N, 1, 64, 64)     | count                                                         |
| PFCGR | (N, 5, 64, 64)     | count, mean, std, skewness, kurtosis of k-mer start positions |

- float32, channels-first (PyTorch); row *i* matches row *i* of the phase/split manifest.
- Corner layout A (1,1), C (−1,1), G (−1,−1), T (1,−1), identical to complexcgr (Avila Cartes et al., 2022).
- Positions are 1-based genome coordinates; windows with non-ACGT bases are skipped.
- PFCGR moments are population (Welford/Terriberry) estimates; std/skewness/kurtosis are 0 below 2/3/4 occurrences, absent k-mers are 0 (Papastathopoulos-Katsaros & Liu, 2025).

## Layout

```
main.py            pipeline entry point
src/config.py      consolidated training config (seed, epochs, tuning settings, paths)
src/splitting.py   phases, splits, caps, near-duplicate clustering
src/data/encoding.py FCGR / PFCGR encoders
src/encode.py      stage-wide encoding, array paths
src/scaling.py     relative units + frozen standardisation
src/visualize.py   overview and per-genome images
src/data/          memmap-backed stage/joint datasets for training and tuning
src/model/         ResNet-50, ConvNeXt-T, CoAtNet-0, ViT-S, Swin-T
src/tuning/        toy CNN, CB-loss beta grid search, Optuna Bayesian HPO on the 2020 stage
src/hf_ckpt.py     epoch-level training checkpoints on the Hugging Face Hub (ephemeral notebooks)
src/monitor/       shared metrics (per-stage/continual), MLflow tracking over cloud Postgres, Optuna dashboard
tests/             encoder, scaling and splitting tests
```
