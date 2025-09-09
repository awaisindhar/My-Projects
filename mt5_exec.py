import time
from dataclasses import dataclass
from typing import Optional
import MetaTrader5 as mt5

@dataclass
class MT5Conn:
    login: int
    password: str
    server: str

def ensure_connected(conn: MT5Conn) -> bool:
    if not mt5.initialize():
        # Try clean re-init
        mt5.shutdown()
        if not mt5.initialize():
            return False
    if conn.login and conn.password and conn.server:
        if not mt5.login(conn.login, password=conn.password, server=conn.server):
            return False
    return True

def _symbol_prep(symbol: str) -> bool:
    info = mt5.symbol_info(symbol)
    if info is None: return False
    if not info.visible:
        return mt5.symbol_select(symbol, True)
    return True

def calc_lot_for_risk(symbol: str, balance: float, risk_pct: float, entry: float, sl: float) -> Optional[float]:
    info = mt5.symbol_info(symbol)
    if not info or sl is None: return None
    tick_value = info.trade_tick_value
    tick_size  = info.trade_tick_size
    if not tick_value or not tick_size: return None
    sl_points = abs(entry - sl) / tick_size
    if sl_points <= 0: return None
    risk_money = balance * (risk_pct/100.0)
    lot = risk_money / (sl_points * tick_value)
    # round to lot step
    step = info.volume_step or 0.01
    lot = max(info.volume_min or 0.01, min(info.volume_max or 100.0, round(lot/step)*step))
    return float(lot)

def place_market(symbol: str, side: str, lot: float, sl: Optional[float], tp: Optional[float], deviation: int=50):
    if not _symbol_prep(symbol):
        return False, "Symbol not available"
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False, "No tick"
    price = tick.ask if side.upper()=="BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if side.upper()=="BUY" else mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "deviation": deviation,
        "magic": 987654,
        "comment": "tg-signal-bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    if sl: request["sl"] = float(sl)
    if tp: request["tp"] = float(tp)

    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        return True, f"OK ticket={result.order or result.deal}"
    return False, f"FAILED retcode={getattr(result,'retcode',None)} msg={getattr(result,'comment',None)}"
