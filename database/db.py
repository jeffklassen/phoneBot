import aiosqlite
import os
from config.settings import settings

_db: aiosqlite.Connection | None = None


async def get_db() -> aiosqlite.Connection:
    global _db
    if _db is None:
        os.makedirs(os.path.dirname(os.path.abspath(settings.database_path)), exist_ok=True)
        _db = await aiosqlite.connect(settings.database_path)
        _db.row_factory = aiosqlite.Row
        await _init_schema(_db)
    return _db


async def close_db():
    global _db
    if _db:
        await _db.close()
        _db = None


async def _init_schema(db: aiosqlite.Connection):
    await db.executescript("""
        CREATE TABLE IF NOT EXISTS organizations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            name_lower  TEXT NOT NULL,
            category    TEXT,
            notes       TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS phone_numbers (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            org_id          INTEGER NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
            number          TEXT NOT NULL,
            label           TEXT,
            is_primary      BOOLEAN DEFAULT 0,
            last_called_at  DATETIME,
            call_success    BOOLEAN,
            notes           TEXT,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS call_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            call_sid        TEXT UNIQUE,
            org_id          INTEGER REFERENCES organizations(id),
            phone_number_id INTEGER REFERENCES phone_numbers(id),
            task            TEXT NOT NULL,
            status          TEXT,
            outcome         TEXT,
            summary         TEXT,
            transcript      TEXT,
            started_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            ended_at        DATETIME,
            hold_duration_s INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS extracted_info (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            call_log_id INTEGER NOT NULL REFERENCES call_log(id) ON DELETE CASCADE,
            key         TEXT NOT NULL,
            value       TEXT NOT NULL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_org_name_lower ON organizations(name_lower);
        CREATE INDEX IF NOT EXISTS idx_phone_number ON phone_numbers(number);
        CREATE INDEX IF NOT EXISTS idx_call_log_sid ON call_log(call_sid);
    """)
    await db.commit()
