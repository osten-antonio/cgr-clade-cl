"Serve the optuna-dashboard UI over any HPO storage."

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna
from optuna_dashboard import run_server

from tuning.hpo_tune import build_storage


def main():
    parser = argparse.ArgumentParser(description="optuna-dashboard over the shared HPO storage")
    parser.add_argument(
        "--storage-url",
        default=None,
        help="Optuna storage to browse: postgresql://... (Neon), sqlite:///..., "
        "(default: meta/hpo/hpo.db)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="interface to bind the dashboard")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    storage = optuna.storages.get_storage(build_storage(args.storage_url))
    print(f"dashboard on http://{args.host}:{args.port}/", flush=True)
    run_server(storage, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
