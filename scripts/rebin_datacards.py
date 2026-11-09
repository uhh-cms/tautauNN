#!/usr/bin/env python3
"""Rebin datacard ROOT shapes onto a compatible set of bin edges."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import hist
import numpy as np
import uproot
from tqdm import tqdm


SHAPES_PATTERN = re.compile(
    r"^shapes_(?:cat_)?(?P<category>.+)_spin_(?P<spin>\d+)_mass_(?P<mass>\d+)\.root$",
)

# SHAPES_ROOT_KEY = "shapes_cat_{year}_{channel}_{category}_spin_{spin}_mass_{mass}"


class BinningMismatch(ValueError):
    def __init__(
        self,
        message: str,
        old_edges: np.ndarray,
        new_edges: list[float],
        index: int | None,
    ):
        super().__init__(message)
        self.old_edges = old_edges.tolist()
        self.new_edges = new_edges
        self.index = index


def _read_binnings(path: Path) -> dict[str, list[float]]:
    with path.open() as file:
        binnings = json.load(file)
    if not isinstance(binnings, dict):
        raise ValueError(f"binning file must contain an object: {path}")
    return {
        key: _extract_edges(value, key, path)
        for key, value in binnings.items()
    }


def _extract_edges(value, key: str, path: Path) -> list[float]:
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], list)
    ):
        value = value[0]
    if not isinstance(value, list) or not all(isinstance(edge, (int, float)) for edge in value):
        raise ValueError(f"invalid binning for {key} in {path}")
    edges = [float(edge) for edge in value]
    if len(edges) < 2 or any(left >= right for left, right in zip(edges, edges[1:])):
        raise ValueError(f"bin edges must be strictly increasing for {key} in {path}")
    return edges


def _file_key(path: Path) -> str:
    match = SHAPES_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"could not parse shape file name: {path.name}")
    return f"{match.group('category')}__s{match.group('spin')}__m{match.group('mass')}"


# def _matching_indices(old_edges: np.ndarray, new_edges: list[float], key: str) -> list[int]:
#     indices = []
#     for index, edge in enumerate(new_edges):
#         matches = np.flatnonzero(np.isclose(old_edges, edge, rtol=0.0, atol=1e-7))
#         if len(matches) != 1:
#             raise BinningMismatch(
#                 f"target edge {edge} is not an edge of the source histogram",
#                 old_edges,
#                 new_edges,
#                 index,
#             )
#         indices.append(int(matches[0]))
#     if indices != sorted(set(indices)):
#         raise BinningMismatch(
#             "target edges are not ordered source edges",
#             old_edges,
#             new_edges,
#             next((i for i in range(1, len(indices)) if indices[i] <= indices[i - 1]), None),
#         )
#     return indices

def _matching_indices(old_edges: np.ndarray, new_edges: list[float]) -> list[int]:
    old_edges = np.asarray(old_edges, dtype=float)
    rounded_old_edges = np.round(old_edges, decimals=7)
    rounded_new_edges = np.round(np.asarray(new_edges, dtype=float), decimals=7)
    if not set(rounded_new_edges).issubset(set(rounded_old_edges)):
        raise BinningMismatch(
            "target edges are not a subset of the source histogram edges",
            old_edges,
            new_edges,
            None,
        )
    indices = [int(np.flatnonzero(rounded_old_edges == edge)[0]) for edge in rounded_new_edges]
    if indices != sorted(set(indices)):
        raise BinningMismatch(
            "target edges are not ordered source edges",
            old_edges,
            new_edges,
            next((i for i in range(1, len(indices)) if indices[i] <= indices[i - 1]), None),
        )
    return indices


def _rebin_histogram(source, new_edges: list[float]):
    source_edges = np.asarray(source.axes[0].edges, dtype=float)
    indices = _matching_indices(source_edges, new_edges)
    if indices == list(range(len(source_edges))):
        # no rebinning needed
        return source
    result = hist.Hist.new.Variable(new_edges, name=source.axes[0].name).Weight()
    source_view = source.view()
    result_view = result.view()
    for new_index, (start, stop) in enumerate(zip(indices, indices[1:])):
        result_view.value[new_index] = source_view.value[start:stop].sum()
        result_view.variance[new_index] = source_view.variance[start:stop].sum()
    return result


def _validate_file(path: Path, target_binnings: dict[str, list[float]]) -> tuple[Path, str]:
    key = _file_key(path)
    if key not in target_binnings:
        raise KeyError(f"no target binning for {key}")
    datacard_path = path.with_name(path.name.replace("shapes_", "datacard_").replace(".root", ".txt"))
    if not datacard_path.exists():
        raise FileNotFoundError(f"missing datacard for {path.name}: {datacard_path}")
    with uproot.open(path) as root_file:
        source_edges = None
        for root_key in root_file.keys():
            histogram = root_file[root_key]
            if not hasattr(histogram, "to_hist"):
                continue
            histogram_edges = np.asarray(histogram.axis().edges(), dtype=float)
            if source_edges is None:
                source_edges = histogram_edges
            elif not np.array_equal(source_edges, histogram_edges):
                raise ValueError(f"histograms have inconsistent source binning in {path}")
        if source_edges is None:
            raise ValueError(f"no histograms found in {path}")
        _matching_indices(source_edges, target_binnings[key])
    return path, key


def _validate_files(
    source_directory: Path,
    target_binnings: dict[str, list[float]],
    n_parallel: int,
    ignore_incompatible: bool = False,
) -> list[tuple[Path, str | None]]:
    files = sorted(source_directory.glob("shapes_*.root"))
    if not files:
        raise FileNotFoundError(f"no shapes_*.root files found in {source_directory}")
    with ThreadPoolExecutor(max_workers=n_parallel) as executor:
        futures = {
            executor.submit(_validate_file, path, target_binnings): path
            for path in files
        }
        jobs = []
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="validating ROOT files",
        ):
            path = futures[future]
            try:
                jobs.append(future.result())
            except BinningMismatch:
                if not ignore_incompatible:
                    raise
                jobs.append((path, None))
        return jobs


def _check_file(path: Path, target_binnings: dict[str, list[float]]) -> dict:
    key = None
    old_edges = None
    new_edges = None
    try:
        key = _file_key(path)
        if key not in target_binnings:
            raise KeyError(f"no target binning for {key}")
        new_edges = target_binnings[key]
        with uproot.open(path) as root_file:
            data_keys = [
                root_key
                for root_key in root_file.keys()
                if "/" in root_key
                and root_key.rsplit("/", 1)[1].split(";", 1)[0] == "data_obs"
            ]
            if len(data_keys) != 1:
                raise ValueError(f"expected one nominal data histogram, found {len(data_keys)} in {path}")
            data_histogram = root_file[data_keys[0]]
            if not hasattr(data_histogram, "to_hist"):
                raise ValueError(f"nominal data object is not a histogram in {path}")
            source_edges = np.asarray(data_histogram.axis().edges(), dtype=float)
            old_edges = source_edges
            indices = _matching_indices(source_edges, new_edges)
            if indices == list(range(len(source_edges))):
                # no rebinning needed
                return {}
    except BinningMismatch as error:
        return {
            "file": path.name,
            "old_binning": error.old_edges,
            "new_binning": error.new_edges,
            "index": error.index,
            "error": str(error),
        }
    except Exception as error:
        result = {"file": path.name, "error": str(error)}
        if old_edges is not None:
            result["old_binning"] = old_edges.tolist()
        if new_edges is not None:
            result["new_binning"] = new_edges
        return result
    return {
        "file": path.name,
        "status": "rebinning needed",
        "old_binning": old_edges.tolist(),
        "new_binning": new_edges,
    }


def _check_files(
    source_directory: Path,
    target_binnings: dict[str, list[float]],
    n_parallel: int,
) -> list[dict]:
    files = sorted(source_directory.glob("shapes_*.root"))
    if not files:
        raise FileNotFoundError(f"no shapes_*.root files found in {source_directory}")
    incompatible = []
    with ThreadPoolExecutor(max_workers=n_parallel) as executor:
        futures = [
            executor.submit(_check_file, path, target_binnings)
            for path in files
        ]
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="checking ROOT files",
        ):
            result = future.result()
            if result:
                incompatible.append(result)
    return incompatible


def _rebin_file(source_path: Path, output_path: Path, target_edges: list[float]) -> None:
    with uproot.open(source_path) as source_file:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        try:
            with uproot.recreate(temporary_path) as output_file:
                for root_key in source_file.keys():
                    source_object = source_file[root_key]
                    key_without_cycle = root_key.split(";", 1)[0]
                    if hasattr(source_object, "to_hist"):
                        output_file[key_without_cycle] = _rebin_histogram(
                            source_object.to_hist(),
                            target_edges,
                        )
            os.replace(temporary_path, output_path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _process_file(
    source_path: Path,
    target: Path,
    target_binnings: dict[str, list[float]],
    ignore_incompatible: bool,
) -> None:
    try:
        _, key = _validate_file(source_path, target_binnings)
    except BinningMismatch:
        if not ignore_incompatible:
            raise
        key = None

    output_path = target / source_path.name
    datacard_name = source_path.name.replace("shapes_", "datacard_").replace(".root", ".txt")
    if key is None:
        shutil.copy2(source_path, output_path)
    else:
        _rebin_file(source_path, output_path, target_binnings[key])
    shutil.copy2(source_path.with_name(datacard_name), target / datacard_name)


def main(
    source_directory: str,
    target_directory: str,
    target_binning_file: str,
    overwrite: bool = False,
    n_parallel: int = 4,
    check_only: bool = False,
    incompatible_output: str | None = None,
    ignore_incompatible: bool = False,
) -> None:
    if n_parallel < 1:
        raise ValueError("n_parallel must be at least 1")
    source = Path(source_directory)
    target_binnings = _read_binnings(Path(target_binning_file))
    if check_only:
        incompatible = _check_files(source, target_binnings, n_parallel)
        output = Path(incompatible_output or source / "incompatible_binnings.json")
        if not Path(output).parent.exists():
            os.makedirs(Path(output).parent, exist_ok=True)
        with output.open("w") as file:
            json.dump(incompatible, file, indent=4)
            file.write("\n")
        num_incompatible = len([result for result in incompatible if "error" in result])
        num_rebinning = len([result for result in incompatible if result.get("status") == "rebinning needed"])
        num_files = len(list(source.glob("shapes_*.root")))
        print(
            f"Checked files: {num_files} total, "
            f"{num_incompatible} incompatible, "
            f"{num_rebinning} rebinning needed"
        )
        return

    target = Path(target_directory)
    files = sorted(source.glob("shapes_*.root"))
    if not files:
        raise FileNotFoundError(f"no shapes_*.root files found in {source}")
    if not overwrite and any((target / path.name).exists() for path in files):
        raise FileExistsError(f"output files already exist in {target}; use --overwrite")
    target.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=n_parallel) as executor:
        futures = [
            executor.submit(
                _process_file,
                path,
                target,
                target_binnings,
                ignore_incompatible,
            )
            for path in files
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="processing ROOT files"):
            future.result()
    shutil.copy2(target_binning_file, target / "bin_edges.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-directory")
    parser.add_argument("--target-directory")
    parser.add_argument("--target-binning-file")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-parallel", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--ignore-incompatible",
        action="store_true",
        help="copy files with incompatible binning instead of aborting",
    )
    parser.add_argument(
        "--incompatible-output",
        help="JSON output path for --check-only (default: source/incompatible_binnings.json)",
    )
    args = parser.parse_args()
    main(**vars(args))
