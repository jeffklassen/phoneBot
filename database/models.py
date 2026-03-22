from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Organization:
    id: Optional[int]
    name: str
    name_lower: str
    category: Optional[str]
    notes: Optional[str]
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class PhoneNumber:
    id: Optional[int]
    org_id: int
    number: str
    label: Optional[str]
    is_primary: bool = False
    last_called_at: Optional[datetime] = None
    call_success: Optional[bool] = None
    notes: Optional[str] = None
    created_at: Optional[datetime] = None


@dataclass
class CallLog:
    id: Optional[int]
    call_sid: str
    task: str
    org_id: Optional[int] = None
    phone_number_id: Optional[int] = None
    status: Optional[str] = None
    outcome: Optional[str] = None
    summary: Optional[str] = None
    transcript: Optional[str] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    hold_duration_s: int = 0


@dataclass
class ExtractedInfo:
    id: Optional[int]
    call_log_id: int
    key: str
    value: str
    created_at: Optional[datetime] = None
