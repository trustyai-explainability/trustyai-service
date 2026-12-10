r"""Warm the explainer index for existing PVC datasets.

The index is derived state, so this is not a data migration: it rewrites no data,
needs no version marker, is idempotent, and is safe to skip - reads rebuild the
index lazily when it disagrees with the stored rows. Running it up front only
moves that one rebuild off the first request.

Usage::

    SERVICE_STORAGE_FORMAT=PVC STORAGE_DATA_FOLDER=/data \\
        python -m trustyai_service.service.data.storage.backfill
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
) -> dict[str, int]:
    """Rebuild the explainer index for the given models (or all stored models).

    Args:
        storage: an initialized PVC storage backend.
        model_ids: models to warm; discovered from stored datasets when omitted.

    Returns:
        dict[str, int]: indexed row count per model.

    """
    models = model_ids if model_ids is not None else await _discover_models(storage)
    indexed: dict[str, int] = {}
    for model_id in models:
        stats = await storage.rebuild_explainer_index(model_id)
        indexed[model_id] = stats.indexed_rows
        logger.info("Indexed %s rows for model=%s", stats.indexed_rows, model_id)
    return indexed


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
    indexed = asyncio.run(backfill(storage, args.models))
    for model_id, rows in sorted(indexed.items()):
        print(f"{model_id}: {rows} rows indexed")  # noqa: T201 - CLI output
    return 0


if __name__ == "__main__":
    sys.exit(main())
