import difflib
import json
from datetime import datetime
from typing import Optional
import phonenumbers

from database.db import get_db
from database.models import Organization, PhoneNumber, CallLog, ExtractedInfo


def _normalize_number(number: str) -> str:
    try:
        parsed = phonenumbers.parse(number, "US")
        return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
    except Exception:
        return number


async def find_org(name: str) -> Optional[Organization]:
    db = await get_db()
    name_lower = name.lower()
    async with db.execute(
        "SELECT * FROM organizations WHERE name_lower LIKE ?", (f"%{name_lower}%",)
    ) as cursor:
        rows = await cursor.fetchall()

    if not rows:
        return None

    # Fuzzy match by name similarity
    best = max(rows, key=lambda r: difflib.SequenceMatcher(None, name_lower, r["name_lower"]).ratio())
    return Organization(
        id=best["id"],
        name=best["name"],
        name_lower=best["name_lower"],
        category=best["category"],
        notes=best["notes"],
    )


async def get_phone_numbers(org_id: int) -> list[PhoneNumber]:
    db = await get_db()
    async with db.execute(
        "SELECT * FROM phone_numbers WHERE org_id = ? ORDER BY is_primary DESC", (org_id,)
    ) as cursor:
        rows = await cursor.fetchall()
    return [
        PhoneNumber(
            id=r["id"], org_id=r["org_id"], number=r["number"], label=r["label"],
            is_primary=bool(r["is_primary"]), notes=r["notes"],
        )
        for r in rows
    ]


async def lookup(org_name: str) -> tuple[Optional[Organization], list[PhoneNumber]]:
    org = await find_org(org_name)
    if not org:
        return None, []
    numbers = await get_phone_numbers(org.id)
    return org, numbers


async def add_entry(org_name: str, number: str, label: str = "main", category: str = None) -> PhoneNumber:
    db = await get_db()
    normalized = _normalize_number(number)
    name_lower = org_name.lower()

    org = await find_org(org_name)
    if not org:
        async with db.execute(
            "INSERT INTO organizations (name, name_lower, category) VALUES (?, ?, ?)",
            (org_name, name_lower, category),
        ) as cursor:
            org_id = cursor.lastrowid
        await db.commit()
    else:
        org_id = org.id

    async with db.execute(
        """INSERT INTO phone_numbers (org_id, number, label, is_primary)
           VALUES (?, ?, ?, ?)""",
        (org_id, normalized, label, 1),
    ) as cursor:
        phone_id = cursor.lastrowid
    await db.commit()

    return PhoneNumber(id=phone_id, org_id=org_id, number=normalized, label=label, is_primary=True)


async def list_all() -> list[tuple[Organization, list[PhoneNumber]]]:
    db = await get_db()
    async with db.execute("SELECT * FROM organizations ORDER BY name") as cursor:
        orgs = await cursor.fetchall()
    result = []
    for org_row in orgs:
        org = Organization(id=org_row["id"], name=org_row["name"], name_lower=org_row["name_lower"],
                           category=org_row["category"], notes=org_row["notes"])
        numbers = await get_phone_numbers(org.id)
        result.append((org, numbers))
    return result


async def create_call_log(call_sid: str, task: str, org_id: int = None, phone_number_id: int = None) -> CallLog:
    db = await get_db()
    async with db.execute(
        "INSERT INTO call_log (call_sid, task, org_id, phone_number_id, status) VALUES (?, ?, ?, ?, 'initiated')",
        (call_sid, task, org_id, phone_number_id),
    ) as cursor:
        log_id = cursor.lastrowid
    await db.commit()
    return CallLog(id=log_id, call_sid=call_sid, task=task, org_id=org_id, phone_number_id=phone_number_id)


async def update_call_log(call_sid: str, **kwargs):
    db = await get_db()
    if not kwargs:
        return
    set_clause = ", ".join(f"{k} = ?" for k in kwargs)
    values = list(kwargs.values()) + [call_sid]
    await db.execute(f"UPDATE call_log SET {set_clause} WHERE call_sid = ?", values)
    await db.commit()


async def save_extracted_info(call_log_id: int, key: str, value: str):
    db = await get_db()
    await db.execute(
        "INSERT INTO extracted_info (call_log_id, key, value) VALUES (?, ?, ?)",
        (call_log_id, key, value),
    )
    await db.commit()


async def get_call_history(limit: int = 10) -> list[dict]:
    db = await get_db()
    async with db.execute(
        """SELECT cl.*, o.name as org_name FROM call_log cl
           LEFT JOIN organizations o ON cl.org_id = o.id
           ORDER BY cl.started_at DESC LIMIT ?""",
        (limit,),
    ) as cursor:
        rows = await cursor.fetchall()
    return [dict(r) for r in rows]
