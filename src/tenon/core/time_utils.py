from datetime import datetime
from zoneinfo import ZoneInfo

ASIA_SHANGHAI = ZoneInfo("Asia/Shanghai")


def now_cst() -> datetime:
    return datetime.now(ASIA_SHANGHAI)


def now_cst_iso() -> str:
    return now_cst().isoformat(timespec="seconds")


def now_cst_compact() -> str:
    return now_cst().strftime("%Y%m%d-%H%M%S")


def to_cst_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        # Assume naive datetimes were constructed in Asia/Shanghai per workspace rule.
        dt = dt.replace(tzinfo=ASIA_SHANGHAI)
    return dt.astimezone(ASIA_SHANGHAI).isoformat(timespec="seconds")
