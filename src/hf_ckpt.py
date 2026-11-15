import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch


def resolve(repo_id=None):
    """Explicit repo id, or the HF_REPO_ID environment variable."""
    return repo_id or os.environ.get("HF_REPO_ID")


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN"))


def ensure_repo(repo_id):
    """Create the checkpoint repo if missing (private); best-effort."""
    try:
        _api().create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    except Exception as e:
        print(f"  warning: could not ensure HF repo {repo_id}: {e}", flush=True)


def _upload(tmp, path_in_repo, repo_id, attempts):
    for attempt in range(1, attempts + 1):
        try:
            _api().upload_file(
                path_or_fileobj=str(tmp), path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model"
            )
            return True
        except Exception as e:
            print(f"  checkpoint upload {path_in_repo} failed (attempt {attempt}/{attempts}): {e}", flush=True)
            time.sleep(2**attempt)
    return False


def save(repo_id, path_in_repo, obj, local_dir=None, attempts=3):
    """torch.save, mirror the file to local_dir, then upload; True on success.

    The local copy is written first so a crash mid-upload still leaves a
    usable checkpoint on disk.
    """
    if not repo_id and not local_dir:
        return False
    ok = True
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / Path(path_in_repo).name
        torch.save(obj, tmp)
        if local_dir:
            dst = Path(local_dir) / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(tmp, dst)
            except Exception as e:
                print(f"  warning: local checkpoint copy to {dst} failed: {e}", flush=True)
                ok = False
        if not repo_id:
            return ok
        return _upload(tmp, path_in_repo, repo_id, attempts) and ok


def save_json(repo_id, path_in_repo, obj, attempts=3):
    """Upload a JSON-serializable object (dict/list of primitives) to path_in_repo."""
    if not repo_id:
        return False
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / Path(path_in_repo).name
        tmp.write_text(json.dumps(obj, indent=2))
        return _upload(tmp, path_in_repo, repo_id, attempts)


def load(repo_id, path_in_repo, local_dir=None):
    """Checkpoint dict from local_dir if present, else the Hub; None when absent.

    local_dir is checked first so a pre-downloaded checkpoint is used without
    a network round-trip; a corrupt local file warns and falls back to the Hub.
    """
    if local_dir:
        f = Path(local_dir) / path_in_repo
        if f.exists():
            try:
                return torch.load(f, map_location="cpu", weights_only=True)
            except Exception as e:
                print(f"  warning: local checkpoint {f} unreadable ({e}); trying the Hub", flush=True)
    if not repo_id:
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    try:
        f = hf_hub_download(
            repo_id=repo_id, filename=path_in_repo, repo_type="model", token=os.environ.get("HF_TOKEN")
        )
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    return torch.load(f, map_location="cpu", weights_only=True)
