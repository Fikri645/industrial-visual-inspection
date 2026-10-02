"""SQLite inspection history with append-only operator events."""
import json
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
import uuid


class ReviewStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS inspections (
                  id TEXT PRIMARY KEY, created_at TEXT NOT NULL, category TEXT NOT NULL,
                  method TEXT NOT NULL, score REAL NOT NULL, decision TEXT NOT NULL,
                  status TEXT NOT NULL, image_name TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                  id INTEGER PRIMARY KEY AUTOINCREMENT, inspection_id TEXT NOT NULL,
                  created_at TEXT NOT NULL, action TEXT NOT NULL, note TEXT NOT NULL,
                  FOREIGN KEY(inspection_id) REFERENCES inspections(id));
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, payload, image_name, inspection_id=None):
        inspection_id = inspection_id or uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        status = "pending" if payload["decision"] in {"review", "reject"} else "automatic_pass"
        with self.connect() as db:
            db.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?,?)",
                       (inspection_id, now, payload["category"], payload["method"], payload["score"],
                        payload["decision"], status, image_name, json.dumps(payload)))
            db.execute("INSERT INTO events(inspection_id,created_at,action,note) VALUES (?,?,?,?)",
                       (inspection_id, now, "inspected", "Model decision: " + payload["decision"]))
        return inspection_id

    def resolve(self, inspection_id, action, note):
        if action not in {"accepted", "rejected"} or len(note.strip()) < 3:
            raise ValueError("Choose accepted/rejected and provide a review note")
        with self.connect() as db:
            row = db.execute("SELECT status FROM inspections WHERE id=?", (inspection_id,)).fetchone()
            if row is None:
                raise KeyError("Inspection not found")
            if row["status"] != "pending":
                raise ValueError("Inspection has already been resolved or passed automatically")
            changed = db.execute("UPDATE inspections SET status=? WHERE id=? AND status='pending'", (action, inspection_id))
            if changed.rowcount != 1:
                raise ValueError("Inspection has already been resolved")
            db.execute("INSERT INTO events(inspection_id,created_at,action,note) VALUES (?,?,?,?)",
                       (inspection_id, datetime.now(timezone.utc).isoformat(), action, note.strip()))

    def request_review(self, inspection_id):
        with self.connect() as db:
            row = db.execute("SELECT status FROM inspections WHERE id=?", (inspection_id,)).fetchone()
            if row is None:
                raise KeyError("Inspection not found")
            if row["status"] == "pending":
                return
            if row["status"] != "automatic_pass":
                raise ValueError("This inspection has already been reviewed")
            changed = db.execute("UPDATE inspections SET status='pending' WHERE id=? AND status='automatic_pass'", (inspection_id,))
            if changed.rowcount == 1:
                db.execute("INSERT INTO events(inspection_id,created_at,action,note) VALUES (?,?,?,?)",
                           (inspection_id, datetime.now(timezone.utc).isoformat(), "review_requested", "Operator requested review of a model pass"))

    def list(self, pending_only=False):
        with self.connect() as db:
            query = "SELECT * FROM inspections" + (" WHERE status='pending'" if pending_only else "")
            rows = [dict(r) for r in db.execute(query + " ORDER BY created_at DESC LIMIT 200")]
            for row in rows:
                event = db.execute("SELECT action,note,created_at FROM events WHERE inspection_id=? AND action IN ('accepted','rejected') ORDER BY id DESC LIMIT 1", (row["id"],)).fetchone()
                row["operator_note"] = event["note"] if event else None
                row["reviewed_at"] = event["created_at"] if event else None
        for row in rows:
            row["payload"] = json.loads(row["payload"])
        return rows

    def export(self):
        with self.connect() as db:
            inspections = [dict(r) for r in db.execute("SELECT * FROM inspections ORDER BY created_at")]
            events = [dict(r) for r in db.execute("SELECT * FROM events ORDER BY id")]
        return dict(inspections=inspections, events=events)
