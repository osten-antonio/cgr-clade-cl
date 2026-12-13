# Effectiveness of Positional-Aware Encoding on Continual SARS-CoV-2 Clade Classification

## Overview

Genomic surveillance of rapidly evolving pathogens such as SARS-CoV-2 requires clade classifiers that accommodate newly emerging lineages without costly full retraining. Alignment-free Frequency Chaos Game Representation (FCGR) maps nucleotide sequences into 2D $k$-mer images for deep classification [1], while Positional FCGR (PFCGR) extends FCGR with per-$k$-mer positional moments (mean, standard deviation, skewness, and kurtosis) as additional channels [2]. However, how CGR-encoded deep classifiers behave under continual class-incremental arrival of viral clades, and whether positional channels improve retention, remains untested.

This study presents a controlled continual-learning benchmark across 60 Nextstrain SARS-CoV-2 clades partitioned into six yearly stages (2020-2025) at $k=6$ ($64\times 64$ inputs). FCGR and PFCGR are evaluated across five vision architectures (ResNet-50, ConvNeXt-T, CoAtNet-0, ViT-S, and Swin-T) trained from scratch under plain fine-tuning (lower bound), Elastic Weight Consolidation (EWC) [3], Learning without Forgetting (LwF) [4], class-balanced Replay (buffer = 2,000) [5], and joint training (upper bound). Class-balanced Replay nearly closes the gap to joint training (up to 0.9869 average incremental macro-F1 with 0.0099 forgetting), whereas regularization alone struggles overall except on ConvNeXt-T + PFCGR under LwF (0.9524). Crucially, the effect of PFCGR is architecture-dependent rather than universal: modernized convolutional (ConvNeXt-T) and pure global-attention (ViT-S) models benefit substantially in continual retention, while hybrid (CoAtNet-0) and hierarchical windowed-attention (Swin-T) models favor FCGR.

---

## Research Questions

- **RQ1 (Encoding over time):** As newer sequence data is added stage by stage, which encoding, FCGR or PFCGR, keeps a clade classifier more accurate across all clades seen so far?
- **RQ2 (Architecture):** How do ResNet-50, ConvNeXt-T, CoAtNet-0, ViT-S, and Swin-T compare on CGR-encoded genomes, jointly and over time?
- **RQ3 (Continual-learning strategy):** How do different continual-learning strategies compare in the forgetting they prevent and the accuracy they retain as newer clades arrive?

---

## Data and Pretrained Weights

- **Dataset:** GenBank-derived open SARS-CoV-2 sequences with Nextstrain / Nextclade clade designations from [Nextstrain Remote Inputs](https://docs.nextstrain.org/projects/ncov/en/latest/reference/remote_inputs.html) (QC-filtered, deduplicated with near-duplicate clustering at cosine $\ge 0.9999$, stratified 70/15/15 splits across yearly stages `2020-2025`, 60 clades).
- **Results & Model Weights:** All evaluation JSON reports and trained checkpoints are available on Hugging Face at [OstenA/fcgr-pfcgr-clade](https://huggingface.co/OstenA/fcgr-pfcgr-clade/tree/main).

---

## Usage

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Run the pipeline end-to-end or by individual stage via `main.py` (steps: `split`, `encode`, `scale`, `cb`, `hpo`, `joint`, `finetune`, `replay`, `ewc`, `lwf`):

```bash
# 1. Data preparation: download Nextstrain open snapshot, split into yearly stages, encode (k=6), and scale
uv run python main.py --dataset open --steps split encode scale

# Small smoke test on the Nextstrain open 100k subset
uv run python main.py --dataset open100k --max-per-clade 20 --steps split encode scale

# Or provide custom Nextstrain-format metadata and FASTA files
uv run python main.py --metadata path/to/metadata.tsv.zst --fasta path/to/sequences.fasta.zst --steps split encode scale

# 2. Tuning: class-balanced loss beta search and Stage-1 Bayesian HPO (Optuna TPE)
uv run python main.py --steps cb
uv run python main.py --steps hpo --models resnet50 convnextt coatnet0 vits swint --encodings fcgr pfcgr

# 3. Joint upper bound (all stages trained together)
uv run python main.py --steps joint --hf-repo OstenA/fcgr-pfcgr-clade

# 4. Continual-learning strategies (loads Stage-1 HPO weights by default; pass --no-continual-init-from-hpo to retrain Stage 1)
uv run python main.py --steps finetune replay ewc lwf --hf-repo OstenA/fcgr-pfcgr-clade

# Optional: track runs with MLflow and select a GPU device
uv run python main.py --steps joint --devices 0 --mlflow-uri postgresql://... --mlflow-artifact-root s3://...
```

Statistical analysis and tests over saved JSON reports in `results/`:

```bash
# Run Wilcoxon + Holm + paired bootstrap (RQ1), Friedman + Nemenyi (RQ2), and strategy summaries (RQ3)
uv run python src/results/stats.py

# Run test suite
uv run pytest
```

---

## Results

### Final-Stage Performance (2020-2025, 60 Clades)

All values report Macro-F1 at stage `2025`: **Inc.** = Average Incremental Macro-F1 ($\uparrow$), **Forg.** = Forgetting Rate ($\downarrow$). Plasticity on new 2025 clades was $\ge 0.9737$ across all continual runs ($\ge 0.9957$ for Replay and Fine-tuning).


| Architecture     | Encoding | Joint Test F1 | Replay Inc. (Forg.) | Fine-tuning Inc. (Forg.) |  LwF Inc. (Forg.)  |  EWC Inc. (Forg.)  |
| :----------------- | :--------- | :-------------: | :-------------------: | :------------------------: | :-------------------: | :-------------------: |
| **ResNet-50**    | FCGR     |    0.9951    |   0.9327 (0.0681)   |     0.2665 (0.8663)     |   0.3574 (0.6958)   |   0.2669 (0.8646)   |
|                  | PFCGR    |    0.9940    |   0.9507 (0.0507)   |     0.2641 (0.8669)     |   0.3862 (0.6828)   |   0.2880 (0.8458)   |
| **ConvNeXt-T**   | FCGR     |    0.9968    |   0.9749 (0.0226)   |     0.6644 (0.3946)     |   0.9094 (0.0748)   |   0.7920 (0.2416)   |
|                  | PFCGR    |    0.9967    | **0.9869 (0.0099)** |   **0.8200 (0.2083)**   | **0.9524 (0.0322)** | **0.9146 (0.0942)** |
| **CoAtNet-0**    | FCGR     |    0.9970    |   0.9730 (0.0272)   |     0.2533 (0.8893)     |   0.5152 (0.5377)   |   0.2623 (0.8774)   |
|                  | PFCGR    |    0.9962    |   0.9492 (0.0522)   |     0.2551 (0.8846)     |   0.2625 (0.8231)   |   0.3269 (0.7974)   |
| **ViT-S**        | FCGR     |    0.9957    |   0.9751 (0.0138)   |     0.2613 (0.8743)     |   0.5062 (0.5379)   |   0.7960 (0.2006)   |
|                  | PFCGR    |    0.9963    |   0.9826 (0.0144)   |     0.5893 (0.4874)     |   0.6439 (0.3836)   |   0.6353 (0.4317)   |
| **Swin-T**       | FCGR     |  **0.9978**  |   0.9852 (0.0109)   |     0.3098 (0.8207)     |   0.4597 (0.6115)   |   0.3709 (0.7485)   |
|                  | PFCGR    |    0.9552    |   0.9112 (0.0850)   |     0.2505 (0.8777)     |   0.2462 (0.8636)   |   0.5204 (0.5424)   |
| **Mean (All 5)** | FCGR     |  **0.9965**  | **0.9682 (0.0285)** |     0.3511 (0.7690)     | **0.5496 (0.4915)** |   0.4976 (0.5865)   |
|                  | PFCGR    |    0.9877    |   0.9561 (0.0424)   |   **0.4358 (0.6650)**   |   0.4982 (0.5571)   | **0.5371 (0.5423)** |

### Architecture Statistical Summary (Clade-Blocked Friedman & Nemenyi, 60 Clades)

All 10 omnibus Friedman tests at final evaluation are significant ($\chi^2 \in [52.1, 148.5]$, $p < 10^{-10}$). Rank `1` = best; Nemenyi W-T-L counts significant ($p < 0.05$) wins, ties, and losses across all 5 strategies (20 pairs per architecture per encoding).


| Architecture   | Joint Rank (FCGR / PFCGR) | Continual Mean Rank (FCGR / PFCGR) | Nemenyi W-T-L (FCGR) | Nemenyi W-T-L (PFCGR) |
| :--------------- | :-------------------------: | :----------------------------------: | :--------------------: | :---------------------: |
| **ConvNeXt-T** |      2.76 / **2.19**      |        **1.88** / **1.43**        |      **15-5-0**      |      **16-4-0**      |
| **ViT-S**      |        3.66 / 2.39        |            3.16 / 2.38            |        3-11-6        |        13-4-3        |
| **CoAtNet-0**  |        2.46 / 2.97        |            3.08 / 3.74            |        4-12-4        |        1-11-8        |
| **Swin-T**     |      **2.44** / 4.59      |            2.96 / 3.88            |        4-13-3        |        0-7-13        |
| **ResNet-50**  |        3.68 / 2.86        |            3.92 / 3.56            |        0-7-13        |        2-10-8        |

### Key Takeaways

- **RQ1 (Encoding):** No significant encoding differences appear in Stage 1 (`2020`, 20/20 ties). By final evaluation, outcomes split `7 FCGR / 11 tie / 7 PFCGR` overall (`5 FCGR / 8 tie / 7 PFCGR` across the 20 continual pairs, vs. `2 / 3 / 0` in joint training). Positional channels primarily aid continual retention rather than static separability, benefiting **ConvNeXt-T** (`+6.0` to `+17.8` pp without replay) and **ViT-S** (`+10.7` to `+25.6` pp), while **Swin-T** and **CoAtNet-0** favor FCGR (`3-2-0` each) and **ResNet-50** is largely invariant.
- **RQ2 (Architecture):** **ConvNeXt-T** ranks #1 across all eight continual `(strategy, encoding)` settings (`31-9-0` overall Nemenyi W-T-L, zero losses). Encoding reverses the transformer ranking: **Swin-T** leads joint FCGR (`0.9978`) but drops to last on PFCGR (`0.9552` joint; `0-7-13`), whereas **ViT-S** rises to #2 overall (`13-4-3` on PFCGR), outperforming **CoAtNet-0** and **ResNet-50**.
- **RQ3 (Strategy):** **Replay** (2,000 exemplars) is the only architecture-agnostic defense against the 2022-2023 forgetting cliff, retaining `0.9682` (FCGR) / `0.9561` (PFCGR) mean incremental macro-F1 (within `0.8-1.2` pp of Joint for top backbones). Regularization alone (`LwF`, `EWC`) is brittle on average (`0.50-0.55`), with **ConvNeXt-T + PFCGR + LwF** (`0.9524` Inc. F1, `0.0322` forgetting) as a notable buffer-free exception.

---

## Citations

[1] J. Avila Cartes, S. Anand, S. Ciccolella, P. Bonizzoni, and G. Della Vedova, "Accurate and fast clade assignment via deep learning and frequency chaos game representation," *GigaScience*, vol. 12, p. giac119, 2022.A. Papastathopoulos-Katsaros and Z. Liu, "Positional frequency chaos game representation for machine learning-based classification of crop lncRNAs," *bioRxiv*, 2025.

[2] J. Kirkpatrick, R. Pascanu, N. Rabinowitz, *et al.*, "Overcoming catastrophic forgetting in neural networks," *Proceedings of the National Academy of Sciences*, vol. 114, no. 13, pp. 3521-3526, 2017.

[3] Z. Li and D. Hoiem, "Learning without forgetting," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 40, no. 12, pp. 2935-2947, 2018.

[4] S.-A. Rebuffi, A. Kolesnikov, G. Sperl, and C. H. Lampert, "iCaRL: Incremental classifier and representation learning," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2001-201
