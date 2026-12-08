#!/usr/bin/env python3
"""Add scattered [OII] and [OIII] doublet columns to diffsky HDF5 files.

For every input file, the following columns are added to both ``cores/data``
and ``synth_cores/data``:

    O_II_3726_obs, O_II_3729_obs
    O_III_4959_obs, O_III_5007_obs

Each new column is computed from its corresponding un-scattered column with
the empirical correction in ``rgrspit_diffsky.emission_lines`` (see
https://rgrspit-diffsky.readthedocs.io/en/latest/demo_grspit_emline_corrections.html):
the line luminosity is rescaled and a common lognormal noise realization is
added to both members of a doublet.

The operation is strictly additive. Files are opened with mode ``r+`` and
existing datasets are never modified. A file is only written if all eight
target datasets are absent; if all eight are already present the file is
skipped; any other (partial) state is rejected so that an incomplete update
cannot be mistaken for a complete one.

Usage
-----
    python add_emline_scatter.py --glob '/data/lc_cores-*.hdf5' -j 8

This script requires the fixed doublet implementation from the
``emline_bugfix`` branch of rgrspit_diffsky (or a later release containing
that fix).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

# Keep JAX on the CPU and avoid grabbing devices in worker processes.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import h5py  # noqa: E402
import hdf5plugin  # noqa: E402  (registers the Blosc2/32026 filter)
import numpy as np  # noqa: E402
from jax import config as jax_config  # noqa: E402
from jax import random as jran  # noqa: E402

from rgrspit_diffsky.emission_lines import oii, oiii  # noqa: E402

# Diffsky luminosities are ~1e40 erg/s, which overflows float32. The library
# (and the empirical correction) must be evaluated in 64-bit precision.
jax_config.update("jax_enable_x64", True)

GROUPS = ("cores", "synth_cores")

# target column -> source column
OII_COLUMNS = {
    "O_II_3726_obs": "O_II_3726",
    "O_II_3729_obs": "O_II_3729",
}
OIII_COLUMNS = {
    "O_III_4959_obs": "O_III_4959",
    "O_III_5007_obs": "O_III_5007",
}
TARGET_COLUMNS = {**OII_COLUMNS, **OIII_COLUMNS}


@dataclass(frozen=True)
class FileResult:
    """Outcome of processing one file."""

    path: str
    status: str  # "updated", "skipped", or "error"
    message: str = ""


def derive_file_seed(base_seed: int, path: Path) -> int:
    """Derive a deterministic per-file seed from the base seed and path."""
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).digest()
    path_seed = int.from_bytes(digest[:8], "little")
    return (base_seed + path_seed) % (2**31 - 1)


def group_keys(root_key: object) -> tuple[object, object]:
    """Split a group key into independent OII and OIII keys."""
    oii_key, oiii_key = jran.split(root_key, 2)
    return oii_key, oiii_key


def compute_columns(
    data: h5py.Group,
    oii_key: object,
    oiii_key: object,
) -> dict[str, np.ndarray]:
    """Compute the four new columns for one ``data`` group."""
    source_names = tuple(TARGET_COLUMNS.values())
    missing = [name for name in source_names if name not in data]
    if missing:
        raise KeyError(f"missing source column(s): {', '.join(missing)}")

    arrays = {
        name: np.asarray(data[name][...], dtype=np.float64)
        for name in source_names
    }
    shapes = {name: arr.shape for name, arr in arrays.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"source columns have inconsistent shapes: {shapes}")
    if any(arr.ndim != 1 for arr in arrays.values()):
        raise ValueError(f"source columns must be one-dimensional: {shapes}")
    if any(np.any(arr < 0) for arr in arrays.values()):
        raise ValueError("source columns contain negative luminosities")

    oii_obs = oii.get_observed_OII(
        arrays["O_II_3726"], arrays["O_II_3729"], oii_key
    )
    oiii_obs = oiii.get_observed_OIII(
        arrays["O_III_4959"], arrays["O_III_5007"], oiii_key
    )
    columns = {
        "O_II_3726_obs": np.asarray(oii_obs[0], dtype=np.float64),
        "O_II_3729_obs": np.asarray(oii_obs[1], dtype=np.float64),
        "O_III_4959_obs": np.asarray(oiii_obs[0], dtype=np.float64),
        "O_III_5007_obs": np.asarray(oiii_obs[1], dtype=np.float64),
    }
    for name, values in columns.items():
        if values.shape != arrays[TARGET_COLUMNS[name]].shape:
            raise ValueError(f"computed column {name} has the wrong shape")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"computed column {name} contains non-finite values")
    return columns


def creation_kwargs(source: h5py.Dataset) -> dict:
    """Match the new dataset's layout/compression to its source dataset."""
    if source.chunks is None:
        return {}
    # The diffsky files use Blosc2 with lz4, bit-shuffle, and level 5.
    return {
        "chunks": source.chunks,
        **hdf5plugin.Blosc2(
            cname="lz4",
            clevel=5,
            filters=hdf5plugin.Blosc2.BITSHUFFLE,
        ),
    }


def write_columns(data: h5py.Group, columns: dict[str, np.ndarray]) -> None:
    """Create the new datasets, copying attributes from their sources."""
    for target, values in columns.items():
        source = data[TARGET_COLUMNS[target]]
        dataset = data.create_dataset(
            target,
            data=values,
            dtype=np.float64,
            **creation_kwargs(source),
        )
        for key, value in source.attrs.items():
            dataset.attrs[key] = value


def check_targets(data: h5py.Group) -> str:
    """Return 'absent', 'complete', or 'partial' for the target columns."""
    present = [name in data for name in TARGET_COLUMNS]
    if not any(present):
        return "absent"
    if all(present):
        return "complete"
    return "partial"


def process_file(
    path_string: str,
    base_seed: int,
    dry_run: bool = False,
) -> FileResult:
    """Add the four scattered columns to one file, in place."""
    path = Path(path_string)
    try:
        with h5py.File(path, "r+") as hfile:
            for group_name in GROUPS:
                if group_name not in hfile:
                    raise KeyError(f"missing group {group_name!r}")
                if "data" not in hfile[group_name]:
                    raise KeyError(f"missing group {group_name}/data")

            states = {
                group_name: check_targets(hfile[f"{group_name}/data"])
                for group_name in GROUPS
            }
            if all(state == "complete" for state in states.values()):
                return FileResult(path_string, "skipped", "columns already present")
            if not all(state == "absent" for state in states.values()):
                detail = ", ".join(
                    f"{group}={state}" for group, state in states.items()
                )
                raise RuntimeError(
                    f"target columns are neither uniformly absent nor complete "
                    f"({detail}); refusing to modify the file"
                )

            file_seed = derive_file_seed(base_seed, path)
            root_key = jran.key(file_seed)
            cores_key, synth_cores_key = jran.split(root_key, 2)
            keys = {
                "cores": group_keys(cores_key),
                "synth_cores": group_keys(synth_cores_key),
            }

            columns = {
                group_name: compute_columns(
                    hfile[f"{group_name}/data"],
                    *keys[group_name],
                )
                for group_name in GROUPS
            }

            if dry_run:
                return FileResult(
                    path_string,
                    "skipped",
                    f"dry run; would add {len(TARGET_COLUMNS)} columns to "
                    f"{', '.join(GROUPS)} (seed={file_seed})",
                )

            for group_name in GROUPS:
                write_columns(hfile[f"{group_name}/data"], columns[group_name])

        return FileResult(
            path_string,
            "updated",
            f"added {len(TARGET_COLUMNS)} columns to {', '.join(GROUPS)} "
            f"(seed={file_seed})",
        )
    except Exception as exc:  # report per-file failures to the parent
        return FileResult(path_string, "error", f"{type(exc).__name__}: {exc}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="*", type=Path, help="HDF5 files to update")
    parser.add_argument(
        "-f",
        "--file-list",
        type=Path,
        help="text file with one HDF5 path per line (# comments allowed)",
    )
    parser.add_argument(
        "-g",
        "--glob",
        dest="globs",
        action="append",
        default=[],
        metavar="PATTERN",
        help=(
            "glob pattern for input files; quote it to prevent shell expansion. "
            "May be given multiple times. Supports ** with recursive matching."
        ),
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="number of worker processes (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="base random seed; a per-file seed is derived from this (default: 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check inputs and report what would be written, without writing",
    )
    return parser.parse_args(argv)


def collect_files(args: argparse.Namespace) -> list[Path]:
    paths = list(args.files)
    if args.file_list is not None:
        lines = args.file_list.read_text().splitlines()
        paths.extend(
            Path(line.strip())
            for line in lines
            if line.strip() and not line.lstrip().startswith("#")
        )
    for pattern in args.globs:
        matches = sorted(glob.glob(pattern, recursive=True))
        if not matches:
            raise ValueError(f"glob pattern matched no files: {pattern}")
        paths.extend(Path(match) for match in matches)
    if not paths:
        raise ValueError("no input files provided")

    # Deduplicate while preserving order so two workers never open one file.
    unique = list(dict.fromkeys(path.resolve() for path in paths))
    missing = [path for path in unique if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "input file(s) not found: " + ", ".join(str(path) for path in missing)
        )
    return unique


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        files = collect_files(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.workers < 1:
        print("error: --workers must be at least 1", file=sys.stderr)
        return 2

    print(
        f"Processing {len(files)} file(s) with {args.workers} worker(s); "
        f"base seed={args.seed}"
    )

    results: list[FileResult] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futures = {
            pool.submit(
                process_file,
                str(path),
                args.seed,
                args.dry_run,
            ): path
            for path in files
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{result.status}] {result.path}: {result.message}")

    n_errors = sum(result.status == "error" for result in results)
    n_updated = sum(result.status == "updated" for result in results)
    n_skipped = sum(result.status == "skipped" for result in results)
    print(f"Done: {n_updated} updated, {n_skipped} skipped, {n_errors} error(s)")
    return 1 if n_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())