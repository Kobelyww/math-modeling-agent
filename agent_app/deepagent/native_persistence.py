from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from agent_app.infra.paths import validate_run_id


class NativePersistenceError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativePersistence:
    runtime_dir: Path
    checkpointer: SqliteSaver
    store: SqliteStore

    @classmethod
    @contextmanager
    def open(cls, runtime_dir: Path | str) -> Iterator[NativePersistence]:
        raw_runtime_dir = Path(runtime_dir)
        if raw_runtime_dir.is_symlink():
            raise NativePersistenceError("runtime directory must not be a symlink")
        if raw_runtime_dir.exists() and not raw_runtime_dir.is_dir():
            raise NativePersistenceError("runtime path must be a directory")
        raw_runtime_dir.mkdir(parents=True, exist_ok=True)
        resolved_runtime_dir = raw_runtime_dir.resolve()

        checkpoint_path = cls._private_database_path(
            resolved_runtime_dir,
            "checkpoints.sqlite3",
        )
        store_path = cls._private_database_path(
            resolved_runtime_dir,
            "store.sqlite3",
        )
        checkpoint_connection: sqlite3.Connection | None = None
        store_connection: sqlite3.Connection | None = None
        try:
            checkpoint_connection = cls._connect(checkpoint_path)
            store_connection = cls._connect(store_path)
            checkpointer = SqliteSaver(
                checkpoint_connection,
                serde=JsonPlusSerializer(pickle_fallback=False),
            )
            store = SqliteStore(store_connection)
            checkpointer.setup()
            store.setup()
            yield cls(
                runtime_dir=resolved_runtime_dir,
                checkpointer=checkpointer,
                store=store,
            )
        finally:
            if store_connection is not None:
                store_connection.close()
            if checkpoint_connection is not None:
                checkpoint_connection.close()

    def thread_config(
        self,
        run_id: str,
        checkpoint_namespace: str = "",
    ) -> dict[str, Any]:
        validate_run_id(run_id)
        configurable = {"thread_id": run_id}
        if checkpoint_namespace:
            configurable["checkpoint_ns"] = checkpoint_namespace
        return {"configurable": configurable}

    @staticmethod
    def _private_database_path(runtime_dir: Path, filename: str) -> Path:
        path = runtime_dir / filename
        if path.is_symlink():
            raise NativePersistenceError(f"{filename} must not be a symlink")
        try:
            path.resolve().relative_to(runtime_dir)
        except ValueError as exc:
            raise NativePersistenceError(
                f"{filename} must remain beneath the runtime directory"
            ) from exc
        return path

    @staticmethod
    def _connect(path: Path) -> sqlite3.Connection:
        connection = sqlite3.connect(
            path,
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection
