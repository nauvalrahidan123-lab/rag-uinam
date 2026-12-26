"""Patch stdlib sqlite3 with pysqlite3 on Linux environments running SQLite < 3.35.0.

ChromaDB requires SQLite >= 3.35.0. On older Linux hosts (such as Streamlit Community
Cloud containers), importing this module at the very top of an entrypoint swaps
``sys.modules["sqlite3"]`` to ``pysqlite3`` safely before ChromaDB initializes.
"""

from __future__ import annotations

import sqlite3
import sys

MIN_SQLITE_VERSION: tuple[int, int, int] = (3, 35, 0)


def apply_sqlite_patch(
    platform: str | None = None,
    sqlite_version_info: tuple[int, ...] | None = None,
) -> bool:
    """Replace ``sys.modules['sqlite3']`` with ``pysqlite3`` when needed on Linux.

    Returns ``True`` if the module was replaced, otherwise ``False``.
    """
    target_platform = sys.platform if platform is None else platform
    version_info = (
        sqlite3.sqlite_version_info
        if sqlite_version_info is None
        else sqlite_version_info
    )

    if not target_platform.startswith("linux"):
        return False

    if version_info >= MIN_SQLITE_VERSION:
        return False

    try:
        import pysqlite3  # type: ignore[import-not-found]
    except ImportError:
        return False

    sys.modules["sqlite3"] = pysqlite3
    return True


apply_sqlite_patch()
