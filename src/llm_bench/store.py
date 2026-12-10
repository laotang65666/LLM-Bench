import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    rounds_done INTEGER NOT NULL DEFAULT 0,
    rounds_total INTEGER NOT NULL DEFAULT 0,
    folder TEXT,
    base_url TEXT,
    config_json TEXT NOT NULL,
    error TEXT
);
"""

# Columns a caller is allowed to update
UPDATABLE = (
    "status",
    "started_at",
    "ended_at",
    "rounds_done",
    "rounds_total",
    "folder",
    "error",
)


def _now() -> str:
    return datetime.now().astimezone().isoformat()


class RunStore:
    """A small SQLite index of runs.

    The files on disk stay the source of truth for results; this table only
    tracks which run produced which directory and what state it is in.
    """

    def __init__(self, path: Path):

        self.path = Path(path)

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self._session() as connection:

            connection.execute("PRAGMA journal_mode=WAL")

            connection.executescript(SCHEMA)

    @contextmanager
    def _session(self):
        """Commit on success and always close the connection."""

        connection = sqlite3.connect(
            self.path,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row

        try:

            with connection:

                yield connection

        finally:

            connection.close()

    def create(
        self,
        *,
        kind: str,
        name: str,
        config: dict,
        base_url: str | None,
        rounds_total: int = 0,
    ) -> str:
        """Insert a queued run and return its id."""

        run_id = uuid.uuid4().hex[:12]

        with self._session() as connection:

            connection.execute(
                "INSERT INTO runs (id, kind, name, status, created_at, "
                "rounds_total, base_url, config_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    kind,
                    name,
                    "queued",
                    _now(),
                    rounds_total,
                    base_url,
                    json.dumps(config, ensure_ascii=False),
                ),
            )

        return run_id

    def update(self, run_id: str, **fields) -> None:
        """Update a subset of columns; unknown names are rejected."""

        changes = {
            name: value for name, value in fields.items()
            if name in UPDATABLE
        }

        if not changes:

            return

        assignments = ", ".join(
            f"{name} = ?" for name in changes
        )

        with self._session() as connection:

            connection.execute(
                f"UPDATE runs SET {assignments} WHERE id = ?",
                (*changes.values(), run_id),
            )

    def get(self, run_id: str) -> dict | None:
        """Return one run as a plain dict."""

        with self._session() as connection:

            row = connection.execute(
                "SELECT * FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()

        return self._to_dict(row) if row else None

    def recent(self, limit: int = 50) -> list[dict]:
        """Most recent runs first."""

        with self._session() as connection:

            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        return [self._to_dict(row) for row in rows]

    def active(self) -> dict | None:
        """The run currently holding the machine, if any."""

        with self._session() as connection:

            row = connection.execute(
                "SELECT * FROM runs WHERE status IN "
                "('queued', 'running') ORDER BY created_at LIMIT 1"
            ).fetchone()

        return self._to_dict(row) if row else None

    def fail_stale(self, reason: str = "服务重启中断") -> int:
        """Mark leftover queued or running rows from a prior process as failed."""

        now = _now()

        with self._session() as connection:

            cursor = connection.execute(
                "UPDATE runs SET status = 'failed', ended_at = ?, error = ? "
                "WHERE status IN ('queued', 'running')",
                (now, reason),
            )

            return cursor.rowcount

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict:
        """Convert a row, expanding the stored configuration."""

        data = dict(row)

        data["config"] = json.loads(data.pop("config_json"))

        return data
