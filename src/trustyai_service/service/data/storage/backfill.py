r"""Warm the explainer index for existing PVC datasets.

The index is derived state, so this is not a data migration: it rewrites no data,
needs no version marker, is idempotent, and is safe to skip - reads rebuild the
index lazily when it disagrees with the stored rows. Running it up front only
moves that one rebuild off the first request.

Usage::

    SERVICE_STORAGE_FORMAT=PVC STORAGE_DATA_FOLDER=/data \\
        python -m trustyai_service.service.data.storage.backfill

Notes:
- Index maintenance is single-process. Do not run this concurrently with
  serving replicas that share the same PVC.
- Read-only mounts cannot warm the index; use a writable mount or a
  read-write role.

"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import TYPE_CHECKING

from trustyai_service.service.constants import INPUT_SUFFIX
from trustyai_service.service.data.storage import get_global_storage_interface

if TYPE_CHECKING:
    from trustyai_service.service.data.storage.pvc import PVCStorage

logger = logging.getLogger(__name__)


async def backfill(
    storage: PVCStorage, model_ids: list[str] | None = None
) -> tuple[dict[str, int], list[str]]:
    """Rebuild the explainer index for the given models (or all stored models).

    One failing model does not abort the rest; failures are logged, summarized,
    and reflected in the process exit code.

    Args:
        storage: an initialized PVC storage backend.
        model_ids: models to warm; discovered from stored datasets when omitted.

    Returns:
        tuple[dict[str, int], list[str]]: indexed row count per model, and the
            list of models that failed (absent from the first element).

    """
    models = model_ids if model_ids is not None else await _discover_models(storage)
    indexed: dict[str, int] = {}
    failures: dict[str, str] = {}
    for model_id in models:
        try:
            stats = await storage.rebuild_explainer_index(model_id)
        except Exception as exc:
            failures[model_id] = f"{type(exc).__name__}"
            logger.warning(
                "Failed to backfill model=%s: %s", model_id, type(exc).__name__
            )
            continue
        indexed[model_id] = stats.indexed_rows
        logger.info("Indexed %s rows for model=%s", stats.indexed_rows, model_id)
    if failures:
        logger.warning(
            "backfill finished with %d failure(s): %s",
            len(failures),
            ", ".join(sorted(failures)),
        )
    return indexed, list(failures)


async def _discover_models(storage: PVCStorage) -> list[str]:
    """Derive model IDs from the input datasets present in storage."""
    names = await storage.list_all_datasets()
    return sorted(
        name[: -len(INPUT_SUFFIX)] for name in names if name.endswith(INPUT_SUFFIX)
    )


def main(argv: list[str] | None = None) -> int:
    """Run the backfill from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="model id to warm (repeatable); defaults to every stored model",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    storage = get_global_storage_interface()
    from trustyai_service.service.data.storage.pvc import PVCStorage  # noqa: PLC0415

    if not isinstance(storage, PVCStorage):
        print(  # noqa: T201 - CLI error output
            "backfill requires PVC storage; set SERVICE_STORAGE_FORMAT=PVC",
            file=sys.stderr,
        )
        return 2
    indexed, failures = asyncio.run(backfill(storage, args.models))
    for model_id, rows in sorted(indexed.items()):
        print(f"{model_id}: {rows} rows indexed")  # noqa: T201 - CLI output
    for model_id in failures:
        print(f"{model_id}: FAILED")  # noqa: T201 - CLI output
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
