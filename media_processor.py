import os, re, subprocess, math
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import cv2
import pytesseract
from PIL import Image
from faster_whisper import WhisperModel

MEDIA_AUDIO_SUFFIX = ".wav"

BULL_WORDS = ["buy", "long", "bull", "bullish", "support", "higher", "breakout"]
BEAR_WORDS = ["sell", "short", "bear", "bearish", "resistance", "lower", "breakdown"]

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def _ffmpeg_extract_audio(video_path: Path, out_wav: Path) -> bool:
    try:
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(out_wav)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out_wav.exists()
    except Exception:
        return False

def load_whisper(model_size: str = "small") -> WhisperModel:
    # CPU inference with int8 quant is fine for VPS
    return WhisperModel(model_size, device="cpu", compute_type="int8")

def transcribe_audio(whisper: WhisperModel, media_path: Path, lang: str = "en") -> str:
    segments, _ = whisper.transcribe(str(media_path), language=lang if lang else None)
    return " ".join(seg.text.strip() for seg in segments if seg.text)

def _ocr_image(p: Path, lang: str = "eng") -> str:
    try:
        img = Image.open(p)
        text = pytesseract.image_to_string(img, lang=lang)
        return text.strip()
    except Exception:
        return ""

def ocr_video_frames(video_path: Path, lang: str, every_sec: int) -> str:
    try:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = int(max(1, round(fps * max(1, every_sec))))
        idx = 0
        texts: List[str] = []
        while True:
            ret = cap.grab()
            if not ret: break
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if pos % step == 0:
                ret, frame = cap.retrieve()
                if not ret: continue
                # quick preproc
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                pil = Image.fromarray(gray)
                t = pytesseract.image_to_string(pil, lang=lang)
                if t: texts.append(t.strip())
            idx += 1
        cap.release()
        return " ".join(texts)
    except Exception:
        return ""

def keyword_scores(text: str) -> Tuple[int,int]:
    t = (text or "").lower()
    bull = sum(1 for w in BULL_WORDS if w in t)
    bear = sum(1 for w in BEAR_WORDS if w in t)
    return bull, bear

NUM = r"(\d+(?:\.\d+)?)"
PRICE_LINE = re.compile(rf"(?:entry|price|@)?\s*{NUM}.*?(?:sl|stop)\s*{NUM}.*?(?:tp|take)\s*{NUM}", re.I)

def extract_levels_from_text(text: str):
    # Very light attempt: return first 3 floats in a "entry sl tp" sequence if seen
    if not text: return None, None, None
    line = ""
    for ln in text.splitlines():
        if PRICE_LINE.search(ln):
            line = ln; break
    if not line:
        # fallback: any three numbers in proximity
        nums = re.findall(NUM, text)
        if len(nums) >= 3:
            try:
                e, s, t = float(nums[0]), float(nums[1]), float(nums[2])
                return e, s, t
            except:
                return None, None, None
        return None, None, None
    nums = re.findall(NUM, line)
    if len(nums) >= 3:
        try:
            return float(nums[0]), float(nums[1]), float(nums[2])
        except:
            return None, None, None
    return None, None, None

def process_image(image_path: Path, tess_lang: str="eng") -> Dict:
    ocr_txt = _ocr_image(image_path, tess_lang)
    b, r = keyword_scores(ocr_txt)
    e, s, t = extract_levels_from_text(ocr_txt)
    return {
        "ocr_text": ocr_txt,
        "bull_kw": b, "bear_kw": r,
        "ocr_entry": e, "ocr_sl": s, "ocr_tp": t
    }

def process_audio(audio_path: Path, whisper: WhisperModel, lang: str="en") -> Dict:
    transcript = transcribe_audio(whisper, audio_path, lang)
    b, r = keyword_scores(transcript)
    e, s, t = extract_levels_from_text(transcript)
    return {
        "transcript": transcript,
        "bull_kw": b, "bear_kw": r,
        "asr_entry": e, "asr_sl": s, "asr_tp": t
    }

def process_video(video_path: Path, whisper: WhisperModel, tess_lang: str="eng", every_sec: int=2, lang: str="en") -> Dict:
    tmp_audio = video_path.with_suffix(MEDIA_AUDIO_SUFFIX)
    asr_txt, ocr_txt = "", ""

    if _ffmpeg_extract_audio(video_path, tmp_audio):
        asr_txt = transcribe_audio(whisper, tmp_audio, lang)
        try:
            tmp_audio.unlink(missing_ok=True)
        except Exception:
            pass

    ocr_txt = ocr_video_frames(video_path, tess_lang, every_sec)

    b1, r1 = keyword_scores(asr_txt)
    b2, r2 = keyword_scores(ocr_txt)
    e1, s1, t1 = extract_levels_from_text(asr_txt)
    e2, s2, t2 = extract_levels_from_text(ocr_txt)

    return {
        "transcript": asr_txt,
        "ocr_text": ocr_txt,
        "bull_kw": (b1+b2), "bear_kw": (r1+r2),
        "asr_entry": e1, "asr_sl": s1, "asr_tp": t1,
        "ocr_entry": e2, "ocr_sl": s2, "ocr_tp": t2
    }
