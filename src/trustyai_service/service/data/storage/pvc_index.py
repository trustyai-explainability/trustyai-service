"""Prediction-ID index and organic-row tail for HDF5-backed explainability reads.

The index is *derived state*. Two invariants make it safe:

1. **The index may lag the data, never lead it.** A committed-row attribute is
   written only after the ID payload, and every read compares it with the input
   dataset row count, so a crash mid-ingest cannot produce a wrong answer.
2. **Lookup is only valid against a sorted view.** Ingest appends to the index in
   arrival order (O(batch)); the sorted view is rebuilt lazily on the first lookup
   after a write, so a burst of batches costs one sort, not one per batch.

Layout inside the HDF5 file that already holds the model's input dataset::

    /__explainer_index__/ids           ids in arrival order (vlen bytes)
    /__explainer_index__/rows          row index per arrival-order entry
    /__explainer_index__/organic       organic row indices, ascending
    /__explainer_index__/sorted_ids    ids sorted, used for binary search
    /__explainer_index__/sorted_rows   row index per sorted entry
    /__explainer_index__/.attrs        version: int, committed_rows: int, dirty: bool
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

INDEX_GROUP = "__explainer_index__"
_IDS = "ids"
_ROWS = "rows"
_ORGANIC = "organic"
_SORTED_IDS = "sorted_ids"
_SORTED_ROWS = "sorted_rows"
VERSION_ATTR = "version"
COMMITTED_ATTR = "committed_rows"
DIRTY_ATTR = "dirty"
FORMAT_VERSION_ATTR = "format_version"
_FORMAT_VERSION = 1
_REQUIRED = (
    f"{INDEX_GROUP}/{_IDS}",
    f"{INDEX_GROUP}/{_ROWS}",
    f"{INDEX_GROUP}/{_ORGANIC}",
)


@dataclass(frozen=True)
class IndexStats:
    """Observable index state, used for health checks and metrics."""

    indexed_rows: int
    organic_rows: int
    version: int
    dirty: bool


def _decode(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def index_exists(db: h5py.File) -> bool:
    """Return whether a usable index is present in this file."""
    if not all(name in db for name in _REQUIRED):
        return False
    return db[INDEX_GROUP].attrs.get(FORMAT_VERSION_ATTR) == _FORMAT_VERSION


def read_stats(db: h5py.File) -> IndexStats:
    """Return index sizes and version, or zeros when the index is absent."""
    if not index_exists(db):
        return IndexStats(indexed_rows=0, organic_rows=0, version=0, dirty=False)
    group = db[INDEX_GROUP]
    committed = group.attrs.get(COMMITTED_ATTR, 0)
    if isinstance(committed, bool) or not isinstance(committed, (int, np.integer)):
        committed = 0
    committed = int(committed)
    id_lengths = [int(db[f"{INDEX_GROUP}/{name}"].shape[0]) for name in (_IDS, _ROWS)]
    organic_length = int(db[f"{INDEX_GROUP}/{_ORGANIC}"].shape[0])
    if committed < 0 or any(length < committed for length in id_lengths):
        committed = 0
    if organic_length > committed:
        committed = 0
    return IndexStats(
        indexed_rows=committed,
        organic_rows=organic_length,
        version=int(group.attrs.get(VERSION_ATTR, 0)),
        dirty=bool(group.attrs.get(DIRTY_ATTR, False)),
    )


def _vlen_bytes() -> np.dtype:
    """Return the variable-length bytes dtype used for ids."""
    return h5py.special_dtype(vlen=bytes)


def _create(
    db: h5py.File,
    ids: Sequence[str],
    rows: Sequence[int],
    organic: Sequence[int],
    *,
    version: int = 0,
) -> None:
    """Create an empty index preloaded with the given entries."""
    if INDEX_GROUP in db:
        del db[INDEX_GROUP]
    group = db.create_group(INDEX_GROUP)
    group.create_dataset(
        _IDS,
        data=np.array([value.encode() for value in ids], dtype=object),
        dtype=h5py.special_dtype(vlen=bytes),
        maxshape=(None,),
        chunks=True,
    )
    group.create_dataset(
        _ROWS, data=np.asarray(rows, dtype=np.int64), maxshape=(None,), chunks=True
    )
    group.create_dataset(
        _ORGANIC,
        data=np.asarray(organic, dtype=np.int64),
        maxshape=(None,),
        chunks=True,
    )
    group.attrs[VERSION_ATTR] = version
    group.attrs[COMMITTED_ATTR] = len(ids)
    group.attrs[FORMAT_VERSION_ATTR] = _FORMAT_VERSION
    group.attrs[DIRTY_ATTR] = True


def _append(
    group: h5py.Group, name: str, values: Sequence[object], dtype: np.dtype | str
) -> None:
    """Append values to a resizable dataset, creating it when absent."""
    incoming = np.asarray(values, dtype=dtype)
    if name not in group:
        group.create_dataset(
            name, data=incoming, dtype=dtype, maxshape=(None,), chunks=True
        )
        return
    dataset = group[name]
    position = dataset.shape[0]
    dataset.resize(position + incoming.shape[0], axis=0)
    dataset[position:] = incoming


def rebuild(db: h5py.File, ids: Sequence[str], organic: Sequence[int]) -> IndexStats:
    """Rebuild the index from a full pass over the data.

    Args:
        db: open HDF5 file holding the input dataset.
        ids: prediction IDs in row order.
        organic: row indices whose tag marks them organic (non-synthetic).

    Returns:
        IndexStats: the rebuilt index state.

    """
    previous_version = (
        int(db[INDEX_GROUP].attrs.get(VERSION_ATTR, 0)) if INDEX_GROUP in db else 0
    )
    for value in organic:
        if value < 0 or value >= len(ids):
            msg = "explainer index organic row value out of bounds"
            raise ValueError(msg)
    _create(
        db,
        ids,
        list(range(len(ids))),
        organic,
        version=previous_version + 1,
    )
    _refresh_sorted(db)
    return read_stats(db)


def record(
    db: h5py.File,
    ids: Sequence[str],
    start_row: int,
    organic: Sequence[int],
) -> IndexStats:
    """Append entries for a batch that was just written to the data dataset.

    Appending is O(batch); the sorted view is refreshed lazily by the next lookup.

    Args:
        db: open HDF5 file.
        ids: prediction IDs of the new rows, in row order.
        start_row: row index of the first new row.
        organic: absolute row indices of the new rows that are organic.

    Returns:
        IndexStats: index state after the append.

    """
    if not ids:
        return read_stats(db)
    previous_version = (
        int(db[INDEX_GROUP].attrs.get(VERSION_ATTR, 0)) if INDEX_GROUP in db else 0
    )
    if not index_exists(db):
        _create(db, [], [], [], version=previous_version)
    group = db[INDEX_GROUP]
    committed = read_stats(db).indexed_rows
    lengths = {name: int(group[name].shape[0]) for name in (_IDS, _ROWS, _ORGANIC)}
    if any(lengths[name] < committed for name in (_IDS, _ROWS)):
        msg = "explainer index is shorter than its committed row count"
        raise ValueError(msg)
    if lengths[_ORGANIC] > committed:
        msg = "explainer index organic tail exceeds its committed row count"
        raise ValueError(msg)
    for name in (_IDS, _ROWS, _ORGANIC):
        if lengths[name] > committed:
            group[name].resize(committed, axis=0)
    # Mark the sorted view dirty before touching any entry. A process death after
    # the ID append but before a trailing dirty marker would otherwise leave a
    # stale sorted view looking current.
    group.attrs[DIRTY_ATTR] = True
    _append(group, _ROWS, range(start_row, start_row + len(ids)), np.int64)
    _append(group, _ORGANIC, organic, np.int64)
    _append(group, _IDS, [value.encode() for value in ids], _vlen_bytes())
    # Commit point: this attribute is written only after the ID payload.
    group.attrs[COMMITTED_ATTR] = committed + len(ids)
    group.attrs[VERSION_ATTR] = previous_version + 1
    return read_stats(db)


def _refresh_sorted(db: h5py.File) -> None:
    """Rebuild the sorted view from the arrival-order datasets.

    Any out-of-range row value (including wrapped negatives) raises
    ``ValueError`` so corrupt on-disk state falls into the rebuild path
    instead of being served as silent wrong rows. The bound is the arrival
    id count, which is always the committed row count at call time.
    """
    group = db[INDEX_GROUP]
    committed = read_stats(db).indexed_rows
    ids = [_decode(value) for value in db[f"{INDEX_GROUP}/{_IDS}"][:committed]]
    rows = [int(value) for value in db[f"{INDEX_GROUP}/{_ROWS}"][:committed]]
    if len(rows) != len(ids):
        msg = "explainer index rows/ids length mismatch"
        raise ValueError(msg)
    for value in rows:
        if value < 0 or value >= committed:
            msg = "explainer index row value out of bounds"
            raise ValueError(msg)
    order = sorted(range(len(ids)), key=lambda position: ids[position])
    for name in (_SORTED_IDS, _SORTED_ROWS):
        if name in group:
            del group[name]
    group.create_dataset(
        _SORTED_IDS,
        data=np.array([ids[position].encode() for position in order], dtype=object),
        dtype=_vlen_bytes(),
        maxshape=(None,),
        chunks=True,
    )
    group.create_dataset(
        _SORTED_ROWS,
        data=np.asarray([rows[position] for position in order], dtype=np.int64),
        maxshape=(None,),
        chunks=True,
    )
    # Only declare the view clean when it provably covers every arrival-order id;
    # a partial refresh must leave the index dirty so readers rebuild it.
    group.attrs[DIRTY_ATTR] = int(group[_SORTED_IDS].shape[0]) != committed


def ensure_sorted(db: h5py.File) -> None:
    """Refresh the sorted view when dirty or incomplete."""
    group = db[INDEX_GROUP]
    committed = read_stats(db).indexed_rows
    complete = all(
        f"{INDEX_GROUP}/{name}" in db
        and int(db[f"{INDEX_GROUP}/{name}"].shape[0]) == committed
        for name in (_SORTED_IDS, _SORTED_ROWS)
    )
    if bool(group.attrs.get(DIRTY_ATTR, True)) or not complete:
        _refresh_sorted(db)


def lookup(db: h5py.File, prediction_id: str) -> int | None:
    """Return the row index for a prediction id, or None when absent/ambiguous."""
    if not index_exists(db):
        return None
    ensure_sorted(db)
    ids = db[f"{INDEX_GROUP}/{_SORTED_IDS}"]
    rows = db[f"{INDEX_GROUP}/{_SORTED_ROWS}"]
    low, high = 0, int(ids.shape[0])
    while low < high:
        middle = (low + high) // 2
        if _decode(ids[middle]) < prediction_id:
            low = middle + 1
        else:
            high = middle
    left = low
    high = int(ids.shape[0])
    while low < high:
        middle = (low + high) // 2
        if _decode(ids[middle]) <= prediction_id:
            low = middle + 1
        else:
            high = middle
    if low - left != 1:
        return None
    return int(rows[left])


def lookup_all(db: h5py.File, prediction_id: str) -> list[int]:
    """Return every row whose id equals ``prediction_id``.

    Empty when absent, more than one when ambiguous — callers fall back to
    the authoritative scan path in both cases they cannot distinguish.
    """
    if not index_exists(db):
        return []
    ensure_sorted(db)
    ids = db[f"{INDEX_GROUP}/{_SORTED_IDS}"]
    rows = db[f"{INDEX_GROUP}/{_SORTED_ROWS}"]
    low, high = 0, int(ids.shape[0])
    while low < high:
        middle = (low + high) // 2
        if _decode(ids[middle]) < prediction_id:
            low = middle + 1
        else:
            high = middle
    left = low
    high = int(ids.shape[0])
    while low < high:
        middle = (low + high) // 2
        if _decode(ids[middle]) <= prediction_id:
            low = middle + 1
        else:
            high = middle
    return [int(rows[position]) for position in range(left, low)]


def scan_lookup(db: h5py.File, prediction_id: str) -> int | None:
    """Resolve an id without writing, for read-only filesystems.

    Linear in the number of indexed rows, so it is a fallback rather than the
    normal path.
    """
    if not index_exists(db):
        return None
    ids = db[f"{INDEX_GROUP}/{_IDS}"]
    rows = db[f"{INDEX_GROUP}/{_ROWS}"]
    found = None
    matches = 0
    for position in range(int(ids.shape[0])):
        try:
            decoded = _decode(ids[position])
        except (UnicodeDecodeError, ValueError):
            # A corrupt id means the index cannot serve this read; the caller
            # falls back to scanning the raw metadata instead.
            return None
        if decoded == prediction_id:
            found = position
            matches += 1
            if matches > 1:
                # Ambiguous id: let the authoritative scan path raise the typed
                # data error instead of picking an arbitrary row.
                return None
    return int(rows[found]) if matches == 1 else None


def organic_tail(db: h5py.File, exclude_row: int | None, count: int) -> list[int]:
    """Return the newest `count` organic rows in ascending row order.

    Ascending order matches what the scan path returns, so a shadow comparison can
    be exact rather than set-based.
    """
    if not index_exists(db) or count < 1:
        return []
    dataset = db[f"{INDEX_GROUP}/{_ORGANIC}"]
    total = int(dataset.shape[0])
    if total == 0:
        return []
    committed = read_stats(db).indexed_rows
    low, high = 0, total
    while low < high:
        middle = (low + high) // 2
        if int(dataset[middle]) < committed:
            low = middle + 1
        else:
            high = middle
    valid = low
    if valid == 0:
        return []
    extra = 1 if exclude_row is not None else 0
    window = min(valid, count + extra)
    candidates = [int(value) for value in dataset[valid - window : valid]]
    selected = [row for row in reversed(candidates) if row != exclude_row][:count]
    return sorted(selected)
