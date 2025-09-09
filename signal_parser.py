import re
from typing import Optional, Dict

PAIR_MAP = {
    "GOLD": "XAUUSD", "XAU": "XAUUSD",
    "SILVER": "XAGUSD", "XAG": "XAGUSD",
    "US100": "NAS100", "NAS100": "NAS100",
    "US30": "US30", "GER40": "GER40",
}

SIDE_WORDS = r"(BUY|SELL|LONG|SHORT)"
PAIR_WORDS = r"([A-Z]{6}|XAUUSD|XAGUSD|GOLD|SILVER|US30|NAS100|US100|GER40)"
NUM = r"(\d+(?:\.\d+)?)"
AT_OPT = r"(?:@|\s+)?"

ENTRY_PAT = rf"(?:ENTRY|ENTER|PRICE|@)?\s*{AT_OPT}{NUM}"
SL_PAT    = rf"(?:SL|S/L|STOP[- ]?LOSS)\s*{AT_OPT}{NUM}"
TP_PAT    = rf"(?:TP|T/P|TAKE[- ]?PROFIT)\s*{AT_OPT}{NUM}"

PATTERN = re.compile(
    rf"\b{SIDE_WORDS}\b.*?\b{PAIR_WORDS}\b.*?(?:{ENTRY_PAT})?"
    rf"(?:.*?{SL_PAT})?"
    rf"(?:.*?{TP_PAT})?",
    re.IGNORECASE
)

NUM_RE = re.compile(NUM, re.IGNORECASE)

def _norm_pair(p: str) -> str:
    p = p.upper()
    return PAIR_MAP.get(p, p)

def _to_float(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    try: return float(s)
    except: return None

def parse_signal(text: str) -> Optional[Dict]:
    if not text or not isinstance(text, str): return None
    t = " ".join(text.split())
    m = PATTERN.search(t)
    if not m: return None

    side = m.group(1).upper()
    pair = _norm_pair(m.group(2))
    post = t[m.end(2):]

    entry = sl = tp = None
    entry_hint = re.search(r"(ENTRY|ENTER|PRICE|@)\s*" + NUM, post, re.IGNORECASE)
    if entry_hint:
        entry = _to_float(entry_hint.group(2))
    else:
        n = NUM_RE.search(post)
        if n: entry = _to_float(n.group(1))

    sl_m = re.search(SL_PAT, t, re.IGNORECASE)
    if sl_m: sl = _to_float(sl_m.group(1))
    tp_m = re.search(TP_PAT, t, re.IGNORECASE)
    if tp_m: tp = _to_float(tp_m.group(1))

    if side == "LONG": side = "BUY"
    if side == "SHORT": side = "SELL"

    return {"side": side, "pair": pair, "entry": entry, "sl": sl, "tp": tp, "raw": text}
