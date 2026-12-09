from dataclasses import dataclass
from pathlib import Path

SEED = 5
EPOCHS = 50
LAST_K = 3  # score = mean val macro-F1 of the last K epochs, prevents noise spikes
PHASE = "2020"
ENCODINGS = ("fcgr", "pfcgr")
WORKERS = 4

META_DIR = Path("meta")


@dataclass(frozen=True)
class CbTuneConfig:
    """CB-loss beta grid search (src/tuning/cb_tune.py)."""

    phase: str = PHASE
    encodings: tuple[str, ...] = ENCODINGS

    betas: tuple[float, ...] = (0.0, 0.9, 0.99, 0.999, 0.9999)
    seeds: tuple[int, ...] = (SEED, SEED + 1, SEED + 2)
    epochs: int = 15
    last_k: int = LAST_K

    batch_size: int = 256
    lr: float = 3e-4

    # per-clade train fraction (preserves the imbalance ratio); small enough
    # that val macro-F1 sits below ceiling, so the beta grid can actually discriminate
    subset_frac: float = 0.1
    workers: int = WORKERS
    out: Path = META_DIR / "cb_tune.json"


@dataclass(frozen=True)
class HpoConfig:
    """Optuna TPE hyperparameter search per architecture x encoding (src/tuning/hpo_tune.py)."""

    phase: str = PHASE
    encodings: tuple[str, ...] = ENCODINGS

    n_trials: int = 30
    epochs: int = EPOCHS
    last_k: int = LAST_K
    subset_frac: int = 1
    workers: int = WORKERS
    # one fixed seed per trial so trials differ only by their HPs
    seeds: tuple[int, ...] = (SEED,)

    heartbeat_interval: int = 60  # seconds between storage heartbeats
    grace_period: int = 720  # a RUNNING trial silent this long is considered dead (crash/kill)
    max_retry: int = 3  # crashed trials are re-queued this many times
    ckpt_every: int = 5  # epochs between HF checkpoint uploads (also on the last epoch)

    local_study_db: Path = META_DIR / "hpo" / "hpo.db"
    out_dir: Path = META_DIR


@dataclass(frozen=True)
class JointConfig:
    """Joint training on every yearly phase at once (src/training/joint.py)."""

    encodings: tuple[str, ...] = ENCODINGS
    epochs: int = EPOCHS
    last_k: int = LAST_K
    seed: int = SEED
    subset_frac: float = 1.0
    workers: int = WORKERS  # DataLoader workers *per training process*
    ckpt_every: int = 5  # epochs between resume/best HF uploads (also on the last epoch)

    mlflow_experiment: str = "joint"

    hpo_dir: Path = META_DIR  # meta/hpo_{model}.json
    reports_dir: Path = META_DIR / "joint"
    weights_dir: Path = META_DIR / "weights"
    ckpt_dir: Path = META_DIR / "ckpts"


@dataclass(frozen=True)
class ContinualConfig:
    """Continual training through the yearly phases (src/training/continual.py)."""

    encodings: tuple[str, ...] = ENCODINGS
    strategies: tuple[str, ...] = ("finetune", "replay", "ewc", "lwf")
    epochs: int = EPOCHS  # per phase
    last_k: int = LAST_K
    seed: int = SEED
    subset_frac: float = 1.0
    # total replay images, split equally over the clades seen so far (iCaRL budget, §4.6);
    # fixed in advance because it cannot be tuned on one stage
    buffer_size: int = 2000
    ewc_lambda: float = 500.0
    ewc_gamma: float = 1.0  # Online EWC decay (1.0 = cumulative Fisher)
    lwf_lambda: float = 1.0
    lwf_temp: float = 2.0
    workers: int = WORKERS
    ckpt_every: int = 5
    # start phase 2020 from the HPO-winning weights instead of retraining it
    init_from_hpo: bool = True

    mlflow_experiment: str = "continual"

    hpo_dir: Path = META_DIR
    reports_dir: Path = META_DIR / "continual"
    weights_dir: Path = META_DIR / "weights"
    ckpt_dir: Path = META_DIR / "ckpts"


@dataclass(frozen=True)
class EwcTuneConfig:
    """EWC lambda grid search across continual phases (src/tuning/ewc_tune.py)."""

    encodings: tuple[str, ...] = ENCODINGS
    lambdas: tuple[float, ...] = (0.0, 10.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0)
    gamma: float = 1.0
    seeds: tuple[int, ...] = (SEED, SEED + 1, SEED + 2)
    epochs: int = 10
    last_k: int = LAST_K

    batch_size: int = 256
    lr: float = 3e-4
    subset_frac: float = 0.1
    workers: int = WORKERS
    out: Path = META_DIR / "ewc_tune.json"


@dataclass(frozen=True)
class LwfTuneConfig:
    """LwF lambda grid search across continual phases (src/tuning/lwf_tune.py)."""

    encodings: tuple[str, ...] = ENCODINGS
    lambdas: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
    temp: float = 2.0
    seeds: tuple[int, ...] = (SEED, SEED + 1, SEED + 2)
    epochs: int = 10
    last_k: int = LAST_K

    batch_size: int = 256
    lr: float = 3e-4
    subset_frac: float = 0.1
    workers: int = WORKERS
    out: Path = META_DIR / "lwf_tune.json"


CB = CbTuneConfig()
HPO = HpoConfig()
JOINT = JointConfig()
CONTINUAL = ContinualConfig()
EWC_TUNE = EwcTuneConfig()
LWF_TUNE = LwfTuneConfig()
