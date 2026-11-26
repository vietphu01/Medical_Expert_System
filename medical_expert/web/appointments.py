"""SQLite storage, demo seed, and atomic booking transactions for V2-03."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import secrets
import sqlite3


VN_TZ = timezone(timedelta(hours=7))
SQLITE_MAX_INT = (1 << 63) - 1
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_PREFIX = "LH-"
CODE_LENGTH = 8
BUSY_TIMEOUT_MS = 10000

DEMO_EXPERTS = (
    (1, "BS. Nguyễn Minh Khang", "Tim mạch"),
    (2, "ThS. BS. Trần Thu Hà", "Nội tiết – Tiểu đường"),
    (3, "BS. Lê Hoàng Nam", "Tiêu hóa – Gan mật"),
    (4, "BS. Phạm Gia Bảo", "Thận – Tiết niệu"),
    (5, "TS. BS. Đặng Thảo Vy", "Nội tổng quát · Đọc phiếu khám"),
)

DEMO_SLOTS = (
    (1, "2026-12-01T08:30:00+07:00"),
    (1, "2026-12-01T10:00:00+07:00"),
    (1, "2026-12-01T14:30:00+07:00"),
    (1, "2026-12-02T09:00:00+07:00"),
    (2, "2026-12-01T09:00:00+07:00"),
    (2, "2026-12-01T15:00:00+07:00"),
    (2, "2026-12-02T08:30:00+07:00"),
    (2, "2026-12-02T14:00:00+07:00"),
    (3, "2026-12-01T10:30:00+07:00"),
    (3, "2026-12-02T09:30:00+07:00"),
    (3, "2026-12-02T15:30:00+07:00"),
    (4, "2026-12-01T13:30:00+07:00"),
    (4, "2026-12-02T10:30:00+07:00"),
    (4, "2026-12-03T08:30:00+07:00"),
    # Expert 5 intentionally has 0 open slots so the empty-slot UI state is testable on first load.
)


class ExpertNotFoundError(LookupError):
    """Raised when the requested expert ID does not exist."""


class SlotNotFoundError(LookupError):
    """Raised when the requested slot ID does not exist."""


class SlotAlreadyBookedError(RuntimeError):
    """Raised when a slot has already been booked by another appointment."""


def _connect(db_path):
    conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    return conn


def _generate_code():
    token = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
    return f"{CODE_PREFIX}{token}"


def _now_vn_iso():
    return datetime.now(VN_TZ).isoformat(timespec="seconds")


def init_appointments_db(db_path):
    """Create appointment tables and seed demo experts/slots idempotently."""
    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS experts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    specialty TEXT NOT NULL
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS slots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    expert_id INTEGER NOT NULL,
                    starts_at TEXT NOT NULL,
                    UNIQUE(expert_id, starts_at),
                    FOREIGN KEY (expert_id) REFERENCES experts(id) ON DELETE CASCADE
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS appointments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL UNIQUE,
                    slot_id INTEGER NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (slot_id) REFERENCES slots(id) ON DELETE CASCADE
                )"""
            )
            expert_count = conn.execute("SELECT COUNT(*) FROM experts").fetchone()[0]
            if expert_count == 0:
                conn.executemany(
                    "INSERT OR IGNORE INTO experts (id, name, specialty) VALUES (?, ?, ?)",
                    DEMO_EXPERTS,
                )
                conn.executemany(
                    "INSERT OR IGNORE INTO slots (expert_id, starts_at) VALUES (?, ?)",
                    DEMO_SLOTS,
                )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def list_experts(db_path):
    """Return all demo experts in deterministic ID order."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT id, name, specialty FROM experts ORDER BY id ASC"
        ).fetchall()
    return [
        {"id": row[0], "name": row[1], "specialty": row[2]}
        for row in rows
    ]


def list_available_slots(db_path, expert_id):
    """Return unbooked slots for an expert, or raise ExpertNotFoundError."""
    if type(expert_id) is not int or expert_id <= 0 or expert_id > SQLITE_MAX_INT:
        raise ExpertNotFoundError(expert_id)
    with closing(_connect(db_path)) as conn:
        exists = conn.execute(
            "SELECT 1 FROM experts WHERE id = ?",
            (expert_id,),
        ).fetchone()
        if exists is None:
            raise ExpertNotFoundError(expert_id)
        rows = conn.execute(
            """SELECT s.id, s.starts_at
               FROM slots s
               LEFT JOIN appointments a ON a.slot_id = s.id
               WHERE s.expert_id = ? AND a.id IS NULL
               ORDER BY s.starts_at ASC, s.id ASC""",
            (expert_id,),
        ).fetchall()
    return [{"id": row[0], "starts_at": row[1]} for row in rows]


def create_appointment(db_path, slot_id):
    """Book a slot inside an atomic BEGIN IMMEDIATE transaction enforcing UNIQUE(slot_id)."""
    if type(slot_id) is not int or slot_id <= 0 or slot_id > SQLITE_MAX_INT:
        raise SlotNotFoundError(slot_id)
    with closing(_connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            slot_row = conn.execute(
                """SELECT s.id, s.expert_id, s.starts_at, e.name, e.specialty
                   FROM slots s
                   JOIN experts e ON e.id = s.expert_id
                   WHERE s.id = ?""",
                (slot_id,),
            ).fetchone()
            if slot_row is None:
                conn.execute("ROLLBACK")
                raise SlotNotFoundError(slot_id)

            booked = conn.execute(
                "SELECT 1 FROM appointments WHERE slot_id = ?",
                (slot_id,),
            ).fetchone()
            if booked is not None:
                conn.execute("ROLLBACK")
                raise SlotAlreadyBookedError(slot_id)

            created_at = _now_vn_iso()
            code = None
            for _ in range(10):
                candidate = _generate_code()
                try:
                    conn.execute(
                        "INSERT INTO appointments (code, slot_id, created_at) VALUES (?, ?, ?)",
                        (candidate, slot_id, created_at),
                    )
                    code = candidate
                    break
                except sqlite3.IntegrityError:
                    # Distinguish slot conflict vs rare booking code collision.
                    if conn.execute(
                        "SELECT 1 FROM appointments WHERE slot_id = ?",
                        (slot_id,),
                    ).fetchone() is not None:
                        conn.execute("ROLLBACK")
                        raise SlotAlreadyBookedError(slot_id)
            if code is None:
                conn.execute("ROLLBACK")
                raise RuntimeError("Could not generate a unique appointment code.")

            conn.execute("COMMIT")
            return {
                "code": code,
                "slot_id": slot_row[0],
                "expert_id": slot_row[1],
                "starts_at": slot_row[2],
                "expert_name": slot_row[3],
                "specialty": slot_row[4],
                "created_at": created_at,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def get_appointment_by_code(db_path, code):
    """Look up a booked appointment by its server-generated code."""
    if not isinstance(code, str):
        return None
    normalized = code.strip().upper()
    if not normalized:
        return None
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """SELECT a.code, a.slot_id, s.expert_id, e.name, e.specialty, s.starts_at, a.created_at
               FROM appointments a
               JOIN slots s ON s.id = a.slot_id
               JOIN experts e ON e.id = s.expert_id
               WHERE a.code = ?""",
            (normalized,),
        ).fetchone()
    if row is None:
        return None
    return {
        "code": row[0],
        "slot_id": row[1],
        "expert_id": row[2],
        "expert_name": row[3],
        "specialty": row[4],
        "starts_at": row[5],
        "created_at": row[6],
    }
