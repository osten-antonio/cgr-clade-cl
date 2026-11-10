from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

from encoding import CHANNELS, K, fcgr, pfcgr
from splitting import open_fasta_text

ENCODINGS = {"fcgr": 1, "pfcgr": len(CHANNELS)}
SPLITS = ("train", "val", "test")


def discover_keys(stage_dir):
    """(phase, split) keys of existing manifests: phases ascending, train/val/test within each."""
    keys = []
    for path in Path(stage_dir).glob("*_*.csv.zst"):
        phase, split = path.name.removesuffix(".csv.zst").split("_", 1)
        if split in SPLITS:
            keys.append((phase, split))
    return sorted(keys, key=lambda k: (int(k[0]), SPLITS.index(k[1])))


def manifest_path(stage_dir, key):
    phase, split = key
    return Path(stage_dir) / f"{phase}_{split}.csv.zst"


def array_path(array_dir, key, name):
    phase, split = key
    return Path(array_dir) / f"{phase}_{split}_{name}.npy"


def load_manifest(stage_dir, key):
    return pd.read_csv(manifest_path(stage_dir, key))


def load_arrays(array_dir, key):
    """Memory-mapped fcgr/pfcgr arrays; row i matches manifest row i."""
    return {name: np.load(array_path(array_dir, key, name), mmap_mode="r") for name in ENCODINGS}


def encode_stages(stage_dir, keys, raw_dir):
    """Stream the filtered FASTA once and write every genome into its stage/split row."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    side = 2**K
    slot = {}
    outputs = {}
    for key in keys:
        strains = load_manifest(stage_dir, key)["strain"]
        slot.update({s: (key, i) for i, s in enumerate(strains)})
        outputs[key] = {
            name: np.lib.format.open_memmap(
                array_path(raw_dir, key, name), mode="w+", dtype=np.float32, shape=(len(strains), ch, side, side)
            )
            for name, ch in ENCODINGS.items()
        }

    done = set()
    with open_fasta_text(Path(stage_dir) / "sequences.fasta.zst") as fh:
        for record in SeqIO.parse(fh, "fasta"):
            if record.id not in slot or record.id in done:
                continue
            key, i = slot[record.id]
            seq = str(record.seq).upper()
            outputs[key]["fcgr"][i, 0] = fcgr(seq, K)
            outputs[key]["pfcgr"][i] = pfcgr(seq, K)
            done.add(record.id)
            if len(done) % 5_000 == 0:
                print(f"  encoded {len(done):,}/{len(slot):,}")

    missing = set(slot) - done
    if missing:
        raise RuntimeError(f"{len(missing):,} manifest strains missing from the filtered FASTA")
    for arrays in outputs.values():
        for arr in arrays.values():
            arr.flush()
    print(f"  encoded {len(done):,} genomes into {raw_dir}")
