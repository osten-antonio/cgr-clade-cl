import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import CONTINUAL, ENCODINGS, HPO, JOINT  # noqa: E402
from encode import discover_keys, encode_stages  # noqa: E402
from scaling import scale_stages  # noqa: E402
from splitting import split_stages  # noqa: E402
from visualize import plot_stages  # noqa: E402

DATASETS = {
    "open100k": ("https://data.nextstrain.org/files/ncov/open/100k", "metadata.tsv.xz", "sequences.fasta.xz"),
    "open": ("https://data.nextstrain.org/files/ncov/open", "metadata.tsv.zst", "sequences.fasta.zst"),
}
STEPS = ("split", "encode", "scale", "cb", "hpo", "joint", *CONTINUAL.strategies)


def fetch(dataset, data_dir):
    base, *names = DATASETS[dataset]
    folder = Path(data_dir) / dataset
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        dest = folder / name
        if not dest.exists():
            print(f"downloading {base}/{name} ...")
            urllib.request.urlretrieve(f"{base}/{name}", dest)
        paths.append(dest)
    # TODO(§4.1): store the snapshot date/version of each download so it can be reported with the results.
    return paths


def parse_args():
    parser = argparse.ArgumentParser(description="SARS-CoV-2 stages -> FCGR/PFCGR encodings -> frozen scaling")
    parser.add_argument("--dataset", choices=DATASETS, default="open", help="Nextstrain open snapshot to download")
    parser.add_argument("--metadata", type=Path, help="custom metadata TSV (overrides --dataset)")
    parser.add_argument("--fasta", type=Path, help="custom FASTA (overrides --dataset)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--max-per-clade", type=int, help="cap every phase/clade/split, for small algorithm runs")
    parser.add_argument("--max-val-test", type=int, help="cap every phase/clade/val+test split, for small algorithm runs")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--models", nargs="+", choices=("resnet50", "coatnet0", "swint", "vits", "convnextt"), help="architectures for the hpo/joint/finetune/replay/ewc/lwf steps (default: all, or every hpo_{model}.json after hpo)")
    parser.add_argument("--encodings", nargs="+", choices=ENCODINGS, help="encodings for the hpo/joint/finetune/replay/ewc/lwf steps (default: both)")
    parser.add_argument("--trials", type=int, default=HPO.n_trials, help="trials per (model, encoding) pair for the hpo step")
    parser.add_argument(
        "--storage-url",
        help="shared Optuna storage for the hpo step: a Neon Postgres URL (postgresql://...), "
        "or sqlite:///... (default: meta/hpo/hpo.db)",
    )
    parser.add_argument(
        "--hf-repo",
        help="HF model repo for mid-trial weight checkpoints (auth via HF_TOKEN, "
        "also via HF_REPO_ID; default: disabled)",
    )
    parser.add_argument("--ckpt-every", type=int, default=None, help="epochs between HF checkpoint uploads (hpo/joint)")
    parser.add_argument("--joint-epochs", type=int, default=JOINT.epochs, help="epochs per (model, encoding) for the joint step")
    parser.add_argument("--continual-epochs", type=int, default=CONTINUAL.epochs, help="epochs per phase for the finetune/replay/ewc/lwf steps")
    parser.add_argument(
        "--devices",
        nargs="+",
        type=int,
        help="CUDA device ids for the joint/finetune/replay/ewc/lwf steps; the first is used (default: first visible GPU)",
    )
    parser.add_argument(
        "--mlflow-uri",
        help="MLflow tracking URI for the joint/finetune/replay/ewc/lwf steps (default: MLFLOW_TRACKING_URI, DB_URL, or local)",
    )
    parser.add_argument(
        "--mlflow-artifact-root",
        help="artifact root for a new experiment, e.g. s3://bucket/prefix (default: MLFLOW_ARTIFACT_ROOT)",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default=JOINT.mlflow_experiment,
        help="MLflow experiment for the joint step",
    )
    parser.add_argument(
        "--continual-mlflow-experiment",
        default=CONTINUAL.mlflow_experiment,
        help="MLflow experiment for the finetune/replay/ewc/lwf steps",
    )
    parser.add_argument(
        "--continual-init-from-hpo",
        action=argparse.BooleanOptionalAction,
        default=CONTINUAL.init_from_hpo,
        help="start continual phase 2020 from the HPO-winning Hub weights instead of retraining it",
    )
    parser.add_argument("--plots", action="store_true", help="overview + per-genome PNGs (small runs only)")
    parser.add_argument("--plots-dir", type=Path, default=Path("docs/images/encodings"))
    return parser.parse_args()


def main():
    args = parse_args()
    stage_dir = args.data_dir / "stages"
    raw_dir = args.data_dir / "encoded" / "raw"
    scaled_dir = args.data_dir / "encoded" / "scaled"

    if "split" in args.steps:
        if (args.metadata is None) != (args.fasta is None):
            raise SystemExit("--metadata and --fasta must be given together")
        metadata, fasta = (args.metadata, args.fasta) if args.metadata else fetch(args.dataset, args.data_dir)
        print("[1/6] split into yearly phases")
        keys = split_stages(metadata, fasta, stage_dir, args.max_per_clade, args.max_val_test)
    else:
        keys = discover_keys(stage_dir)
    if not keys:
        raise SystemExit(f"no manifests in {stage_dir}; run the split step first")

    if "encode" in args.steps:
        print("[2/6] encode FCGR + PFCGR")
        encode_stages(stage_dir, keys, raw_dir)

    if "scale" in args.steps:
        print("[3/6] scale with statistics frozen on the first phase's train split")
        scale_stages(stage_dir, raw_dir, scaled_dir, keys)

    if "cb" in args.steps:
        print("[4/6] grid-search CB-loss beta on the 2020 stage")
        from tuning import run

        run(data_dir=args.data_dir)

    if "hpo" in args.steps:
        print("[5/6] Bayesian hyperparameter optimisation (Optuna) per architecture x encoding")
        from tuning import run_hpo

        run_hpo(
            data_dir=args.data_dir, models=args.models, encodings=args.encodings, trials=args.trials,
            storage_url=args.storage_url, hf_repo=args.hf_repo,
            ckpt_every=args.ckpt_every or HPO.ckpt_every,
        )

    if "joint" in args.steps:
        print("[6/6] joint training on all phases at once")
        from training import run_joint_training

        run_joint_training(
            models=args.models,
            encodings=args.encodings,
            data_dir=args.data_dir,
            epochs=args.joint_epochs,
            ckpt_every=args.ckpt_every or JOINT.ckpt_every,
            devices=args.devices,
            hf_repo=args.hf_repo,
            mlflow_uri=args.mlflow_uri,
            mlflow_artifact_root=args.mlflow_artifact_root,
            experiment=args.mlflow_experiment,
        )

    for strategy in CONTINUAL.strategies:  # independent runs: separate reports, checkpoints, MLflow runs
        if strategy in args.steps:
            print(f"[{strategy}] continual training through the yearly phases")
            from training import run_continual_training

            run_continual_training(
                strategies=(strategy,),
                models=args.models,
                encodings=args.encodings,
                data_dir=args.data_dir,
                epochs=args.continual_epochs,
                ckpt_every=args.ckpt_every or CONTINUAL.ckpt_every,
                init_from_hpo=args.continual_init_from_hpo,
                devices=args.devices,
                hf_repo=args.hf_repo,
                mlflow_uri=args.mlflow_uri,
                mlflow_artifact_root=args.mlflow_artifact_root,
                experiment=args.continual_mlflow_experiment,
            )

    # TODO(§4.6): feature retention via a linear probe on the frozen features after each phase.

    # TODO(§4.7): Friedman + Nemenyi across architectures, per-architecture Wilcoxon FCGR vs PFCGR
    #  with Holm correction, McNemar or bootstrap CI on macro-F1, plus params/FLOPs/latency for RQ2.

    if args.plots:
        print("plots")
        plot_stages(stage_dir, raw_dir, keys, args.plots_dir)


if __name__ == "__main__":
    main()
