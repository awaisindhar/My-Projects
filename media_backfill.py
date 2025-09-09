import os
from pathlib import Path
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from telethon import TelegramClient
from telethon.tl.types import PeerChannel

from media_processor import load_whisper, process_image, process_audio, process_video

def env(name, default=""):
    v = os.getenv(name, default)
    return v if v is not None else default

async def resolve_any_channel(client: TelegramClient, cid: str, handle: str, invite: str):
    from telethon.tl.types import PeerChannel
    if cid:
        try: return await client.get_entity(PeerChannel(int(cid)))
        except: pass
    if handle:
        try: return await client.get_entity(handle)
        except: pass
    if invite:
        try: return await client.get_entity(invite)
        except: pass
    # fallback picker
    print("\nSelect the channel by number:")
    dialogs = [d async for d in client.iter_dialogs()]
    for i, d in enumerate(dialogs):
        print(f"[{i:02d}] {d.name}")
    ix = int(input("Enter number: ").strip())
    return dialogs[ix].entity

async def main():
    load_dotenv("config.env")
    api_id = int(env("API_ID","0") or "0")
    api_hash = env("API_HASH","")
    phone = env("PHONE_NUMBER","")
    if not api_id or not api_hash or not phone:
        print("Fill API_ID/API_HASH/PHONE_NUMBER in config.env"); return

    media_dir = Path(env("MEDIA_DIR","data/media")); media_dir.mkdir(parents=True, exist_ok=True)
    csv_out = Path("data/media_features.csv"); csv_out.parent.mkdir(parents=True, exist_ok=True)

    channel_id = env("CHANNEL_ID","")
    channel_handle = env("CHANNEL_HANDLE","")
    invite = env("CHANNEL_INVITE_LINK","")

    whisper = load_whisper(env("WHISPER_MODEL_SIZE","small"))
    tess_lang = env("TESSERACT_LANG","eng")
    frame_every = int(env("FRAME_EVERY_SEC","2") or "2")

    session_file = Path("data") / f"userbot_{phone.replace('+','')}.session"
    client = TelegramClient(str(session_file), api_id, api_hash)
    await client.connect()
    if not await client.is_user_authorized():
        try:
            await client.send_code_request(phone, force_sms=True)
        except TypeError:
            await client.send_code_request(phone)
        code = input("Enter Telegram code (SMS recommended): ").strip()
        await client.sign_in(phone=phone, code=code)

    entity = await resolve_any_channel(client, channel_id, channel_handle, invite)

    rows = []
    async for msg in client.iter_messages(entity, limit=500):  # adjust depth
        mid = msg.id
        dt = msg.date.strftime("%Y-%m-%d %H:%M:%S")
        if msg.photo:
            path = await msg.download_media(file=media_dir / f"{mid}_img.jpg")
            feats = process_image(Path(path), tess_lang)
        elif msg.voice or (msg.audio and not msg.video):
            path = await msg.download_media(file=media_dir / f"{mid}_audio.ogg")
            feats = process_audio(Path(path), whisper)
        elif msg.video or (msg.document and getattr(msg.document, 'mime_type', '').startswith('video')):
            path = await msg.download_media(file=media_dir / f"{mid}_video.mp4")
            feats = process_video(Path(path), whisper, tess_lang, frame_every)
        else:
            continue
        feats["message_id"] = mid
        feats["ts"] = dt
        rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(csv_out, index=False)
    print(f"Saved media features → {csv_out}  rows={len(df)}")
    await client.disconnect()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
