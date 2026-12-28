"""Durable task and event history stored locally in SQLite."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

class Memory:
    def __init__(self, workspace: Path):
        home = workspace / ".forgeagent"
        home.mkdir(parents=True, exist_ok=True)
        self.path = home / "memory.sqlite3"
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, goal TEXT NOT NULL, plan TEXT NOT NULL, status TEXT NOT NULL, created TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, created TEXT NOT NULL)")

    @contextmanager
    def _connect(self):
        # sqlite3.Connection's context manager commits/rolls back transactions,
        # but does NOT close the connection. Explicitly close it so Windows can
        # remove temporary workspaces after tests.
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_task(self, goal: str, plan: dict) -> int:
        with self._connect() as db:
            cur = db.execute("INSERT INTO tasks(goal,plan,status,created) VALUES(?,?,?,?)",
                (goal, json.dumps(plan, ensure_ascii=False), "running", datetime.now(timezone.utc).isoformat()))
            return int(cur.lastrowid)

    def event(self, task_id: int, kind: str, payload: dict):
        with self._connect() as db:
            db.execute("INSERT INTO events(task_id,kind,payload,created) VALUES(?,?,?,?)",
                (task_id, kind, json.dumps(payload, ensure_ascii=False), datetime.now(timezone.utc).isoformat()))

    def finish(self, task_id: int, status: str):
        with self._connect() as db:
            db.execute("UPDATE tasks SET status=? WHERE id=?", (status, task_id))

    def recent(self, limit: int = 8) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT id,goal,status,created FROM tasks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
