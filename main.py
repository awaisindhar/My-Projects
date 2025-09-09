import os
import asyncio
from pathlib import Path
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from telethon import TelegramClient, events
from telethon.tl.types import PeerChannel

import MetaTrader5 as mt5
from signal_parser import parse_signal
from mt5_exec import MT5Conn, ensure_connected, calc_lot_for_risk, place_market
from ai_infer import load_model, predict_win_prob
from media_processor import load_whisper, process_image, process_audio, process_video

def env(name, default=""):
    v = os.getenv(name, default)
    return v if v is not None else default

def append_csv(csv_path: Path, row: dict):
    df = pd.DataFrame([row])
    header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", index=False, header=header)

async def resolve_channel(client: TelegramClient, cid: str, handle: str, invite: str):
    if cid:
        try: return await client.get_entity(PeerChannel(int(cid)))
        except Exception as e: logger.warning(f"CHANNEL_ID lookup failed: {e}")
    if handle:
        try: return await client.get_entity(handle)
        except Exception as e: logger.warning(f"CHANNEL_HANDLE lookup failed: {e}")
    if invite:
        try: return await client.get_entity(invite)
        except Exception as e: logger.warning(f"INVITE lookup failed: {e}")
    # picker
    print("\nNo channel set. Scanning your dialogs…")
    dialogs = [d async for d in client.iter_dialogs()]
    for i, d in enumerate(dialogs):
        print(f"[{i:02d}] {(d.is_channel and 'CHANNEL') or (d.is_group and 'GROUP') or 'USER'} - {d.name}")
    ix = int(input("Enter number: ").strip())
    return dialogs[ix].entity

async def main():
    load_dotenv("config.env")

    mode = env("MODE","SHADOW").upper()
    api_id = int(env("API_ID","0") or "0")
    api_hash = env("API_HASH","")
    phone = env("PHONE_NUMBER","")

    data_dir = Path(env("DATA_DIR","data")); data_dir.mkdir(parents=True, exist_ok=True)
    log_dir  = Path(env("LOG_DIR","logs"));  log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(env("CSV_PATH","data/trades_shadow.csv"))
    media_dir = Path(env("MEDIA_DIR","data/media")); media_dir.mkdir(parents=True, exist_ok=True)
    logger.add(log_dir / "runtime.log", rotation="2 MB")

    if not api_id or not api_hash or not phone:
        logger.error("Fill API_ID, API_HASH, PHONE_NUMBER in config.env"); return

    channel_id    = env("CHANNEL_ID","")
    channel_handle= env("CHANNEL_HANDLE","")
    invite_link   = env("CHANNEL_INVITE_LINK","")

    # AI + media setup
    ai_enabled   = env("AI_ENABLED","true").lower()=="true"
    ai_threshold = float(env("AI_THRESHOLD_PASS","0.6") or "0.6")
    model_path   = env("MODEL_PATH","data/models/clf_winprob.pkl")
    model        = load_model(model_path) if ai_enabled else None

    whisper_model = load_whisper(env("WHISPER_MODEL_SIZE","small"))
    tess_lang     = env("TESSERACT_LANG","eng")
    frame_every   = int(env("FRAME_EVERY_SEC","2") or "2")

    # MT5 init if LIVE
    if mode == "LIVE":
        conn = MT5Conn(login=int(env("MT5_LOGIN","0") or "0"),
                       password=env("MT5_PASSWORD",""),
                       server=env("MT5_SERVER",""))
        if not ensure_connected(conn):
            logger.error("MT5 connection failed."); return
        logger.info("MT5 connected.")

    session_file = data_dir / f"userbot_{phone.replace('+','')}.session"
    client = TelegramClient(str(session_file), api_id, api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        logger.info("First login: sending code (prefer SMS).")
        try:
            await client.send_code_request(phone, force_sms=True)
        except TypeError:
            await client.send_code_request(phone)
        code = input("Enter Telegram code (SMS): ").strip()
        await client.sign_in(phone=phone, code=code)
        logger.info("✅ Telegram session saved.")

    entity = await resolve_channel(client, channel_id, channel_handle, invite_link)
    logger.info(f"Channel resolved: {getattr(entity,'id',entity)}")

    # --- Live listener for text + media ---
    @client.on(events.NewMessage(chats=entity))
    async def handler(event):
        row = {
            "ts": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "message_id": event.id
        }

        parsed = None
        if event.message and event.message.message:
            parsed = parse_signal(event.message.message)
            if parsed:
                row.update({
                    "side": parsed["side"], "pair": parsed["pair"],
                    "entry": parsed["entry"], "sl": parsed["sl"], "tp": parsed["tp"]
                })

        # MEDIA handling
        feats_media = {}
        if event.photo:
            path = await event.download_media(file=media_dir / f"{event.id}_img.jpg")
            feats_media = process_image(Path(path), tess_lang)
        elif event.voice or (event.audio and not event.video):
            path = await event.download_media(file=media_dir / f"{event.id}_audio.ogg")
            feats_media = process_audio(Path(path), whisper_model)
        elif event.video or (event.document and getattr(event.document, 'mime_type', '').startswith('video')):
            path = await event.download_media(file=media_dir / f"{event.id}_video.mp4")
            feats_media = process_video(Path(path), whisper_model, tess_lang, frame_every)

        if feats_media:
            row.update(feats_media)

        # If text missing levels, try to backfill from media
        for k_src, k_dst in [("asr_entry","entry"),("asr_sl","sl"),("asr_tp","tp"),
                             ("ocr_entry","entry"),("ocr_sl","sl"),("ocr_tp","tp")]:
            if k_src in row and row.get(k_dst) in (None, "", float("nan")) and row[k_src] not in (None, "", float("nan")):
                row[k_dst] = row[k_src]

        # Require minimal fields to consider a trade
        has_min = all(k in row and row[k] not in (None, "", float("nan")) for k in ("side","pair","entry","sl","tp"))
        # AI gate
        if ai_enabled and has_min:
            pr = predict_win_prob(model, {
                "ts": row["ts"], "side": row["side"], "pair": row["pair"],
                "entry": row["entry"], "sl": row["sl"], "tp": row["tp"],
                "bull_kw": row.get("bull_kw",0), "bear_kw": row.get("bear_kw",0),
                "asr_entry": row.get("asr_entry"), "asr_sl": row.get("asr_sl"), "asr_tp": row.get("asr_tp"),
                "ocr_entry": row.get("ocr_entry"), "ocr_sl": row.get("ocr_sl"), "ocr_tp": row.get("ocr_tp"),
            })
            row["ai_prob"] = pr
            if pr < ai_threshold:
                logger.info(f"AI filtered (p={pr:.2f} < {ai_threshold}): msg={event.id}")
                append_csv(csv_path, row)
                return

        append_csv(csv_path, row)
        logger.info(f"Accepted msg={event.id} row={row}")

        if mode == "LIVE" and has_min:
            # concurrency guard
            max_ccy = int(env("MAX_CONCURRENT_TRADES","3") or "3")
            if mt5.positions_total() >= max_ccy:
                logger.warning("Max concurrent trades reached."); return
            acc = mt5.account_info()
            lot = None
            if env("RISK_MODE","PCT").upper()=="PCT":
                lot = calc_lot_for_risk(row["pair"], acc.balance, float(env("RISK_PER_TRADE_PCT","1.0")), float(row["entry"]), float(row["sl"]))
            if not lot:
                lot = float(env("FIXED_LOT","0.10"))
            ok, msg = place_market(row["pair"], row["side"], lot, float(row["sl"]), float(row["tp"]),
                                   deviation=int(env("DEVIATION_POINTS","50") or "50"))
            if ok: logger.info(f"EXECUTED: {msg}")
            else:  logger.error(f"EXEC FAIL: {msg}")

    logger.info(f"Running in {mode} mode. Listening (text + media)…")
    await client.run_until_disconnected()

if __name__ == "__main__":
    asyncio.run(main())
