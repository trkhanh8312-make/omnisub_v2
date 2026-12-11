import io
import json
import logging
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import BackgroundTasks, FastAPI, Form, UploadFile, File, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from omnivoice import OmniVoice, VoiceClonePrompt

from subtitle_sync import LANGUAGES, PROFILES, build_srt, detect_language, words_from_asr_chunks

DATA_DIR = Path(os.environ.get("OMNISUB_DATA_DIR", "/content/omnisub_data"))
PROFILES_DIR = DATA_DIR / "profiles"
INDEX_PATH = DATA_DIR / "profiles.json"
FRONTEND_DIR = os.environ.get("OMNISUB_FRONTEND_DIR", "/content/omnisub_frontend")
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

# ---- Log có timestamp/level rõ ràng (in ra stdout, cell 7 đã redirect vào omnisub_v2.log) ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("omnisub")

# Buộc các phép toán GPU (cuBLAS/cuDNN) luôn chọn cùng 1 thuật toán giữa các lần chạy.
# torch.manual_seed() một mình không chặn được kiểu sai lệch cực nhỏ này — đây là lớp
# bảo hiểm thêm, không phụ thuộc gì vào nội bộ model. warn_only=True để không làm crash
# nếu có phép toán nào chưa hỗ trợ chế độ xác định, chỉ cảnh báo trong log.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception as e:
    logger.warning(f"Không bật được use_deterministic_algorithms: {e}")

# Giới hạn văn bản: người dùng thường dùng ~1000-2000 từ, chặn cứng ở 3000 từ.
HARD_WORD_LIMIT = 3000
SR = 24000

# Không tự chia nhỏ văn bản ở tầng backend — model OmniVoice tự chia đoạn nội bộ
# khi cần (dùng mặc định của thư viện: audio_chunk_threshold=30s, audio_chunk_duration=15s)
# và giữ liên tục phong cách tốt hơn tự cắt câu rồi gọi generate() rời rạc.
GEN_NUM_STEP = int(os.environ.get("OMNISUB_NUM_STEP", "32"))  # mặc định thư viện
GEN_SPEED = float(os.environ.get("OMNISUB_SPEED", "1.0"))  # >1.0 nhanh hơn, <1.0 chậm hơn (mặc định thư viện: 1.0)

# Giới hạn file mẫu giọng khi upload
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_REF_SECONDS = 0.5
MAX_REF_SECONDS = 120
PREVIEW_SECONDS = 8  # đoạn mẫu ngắn giữ lại để nghe thử trong thư viện
MAX_PROFILES = 20  # giới hạn số giọng lưu trong thư viện
NAME_MAX_LEN = 80  # giới hạn độ dài tên giọng nói
REF_TEXT_MAX_LEN = 500  # giới hạn độ dài ref_text (transcript của mẫu giọng)

# Dọn job cũ khỏi bộ nhớ
JOB_RESULT_TTL = 30 * 60  # job đã xong nhưng không ai lấy audio -> xoá sau 30 phút
JOB_STALE_TTL = 2 * 60 * 60  # job kẹt bất thường quá 2 tiếng -> xoá luôn (an toàn)

# profile_id / job_id đều là uuid4().hex[:12] -> chỉ gồm hex 12 ký tự.
# Bắt buộc khớp định dạng này trước khi ghép vào đường dẫn file, tránh path traversal
# (vd ai đó gửi profile_id="../../etc/passwd" qua URL).
ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _validate_id(id_: str):
    if not ID_RE.fullmatch(id_ or ""):
        raise HTTPException(400, "ID không hợp lệ")


# \n thô trong văn bản dán vào khiến OmniVoice đọc giật cục tại điểm xuống dòng —
# thay bằng khoảng trắng và gộp khoảng trắng thừa trước khi đưa vào generate().
def _normalize_text(text: str) -> str:
    text = re.sub(r"\s*[\r\n]+\s*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


app = FastAPI()

device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32
logger.info(f"Đang tải model OmniVoice lên {device}...")
MODEL = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=dtype, load_asr=True)
logger.info("Model đã sẵn sàng.")

# ---- Cố định giọng đọc giữa các lần gọi ----
# OmniVoiceGenerationConfig không có tham số "seed" — chỉ có class_temperature
# (mặc định 0.0, greedy) và position_temperature (mặc định 5.0, dùng nhiễu Gumbel).
# Nên tự reseed RNG toàn cục (torch/numpy) trước mỗi lần generate() để cố định kết quả.
GEN_SEED = int(os.environ.get("OMNISUB_SEED", "42"))
logger.info(f"Cố định giọng đọc bằng reseed thủ công (torch.manual_seed={GEN_SEED}).")


def _reseed_rng():
    """Đặt lại RNG toàn cục ngay trước mỗi lần generate(), để cùng văn bản + cùng
    giọng luôn ra cùng kết quả giữa các lần đọc."""
    torch.manual_seed(GEN_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(GEN_SEED)
    np.random.seed(GEN_SEED)


GEN_LOCK = threading.Lock()  # chỉ chạy 1 job trên GPU tại một thời điểm
JOBS: dict = {}  # job_id -> {status, total, done, audio_bytes, gen_time, error, created}


def _cleanup_jobs():
    """Xoá job đã xong lâu mà không ai lấy kết quả, và job kẹt bất thường quá lâu."""
    now = time.time()
    stale = []
    for jid, job in JOBS.items():
        age = now - job.get("created", now)
        if job["status"] in ("done", "error") and age > JOB_RESULT_TTL:
            stale.append(jid)
        elif age > JOB_STALE_TTL:
            stale.append(jid)
    for jid in stale:
        JOBS.pop(jid, None)
    if stale:
        logger.info(f"Đã dọn {len(stale)} job cũ khỏi bộ nhớ.")


def _has_active_job():
    return any(j["status"] in ("pending", "running") for j in JOBS.values())


def _load_index():
    return json.loads(INDEX_PATH.read_text()) if INDEX_PATH.exists() else []


def _save_index(items):
    INDEX_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2))


def _release_if_done(job_id: str):
    """Xoá job khỏi bộ nhớ khi client đã lấy xong audio (và SRT, nếu có)."""
    job = JOBS.get(job_id)
    if not job:
        return
    srt_pending = job.get("srt_bytes") is not None and not job.get("srt_fetched")
    if job.get("audio_fetched") and not srt_pending:
        JOBS.pop(job_id, None)


def _transcribe_words(wav: np.ndarray, lang: Optional[str]):
    """Chạy Whisper (đã tải sẵn cùng model, load_asr=True) trên audio cuối cùng để lấy mốc
    thời gian từng từ. Trả về (danh sách Word, mức: 'word' | 'segment' | 'none').

    Chỉ dùng để lấy THỜI GIAN — chữ trong SRT vẫn là kịch bản gốc."""
    pipe = getattr(MODEL, "_asr_pipe", None)
    if pipe is None:
        MODEL.load_asr_model()
        pipe = MODEL._asr_pipe

    duration = len(wav) / float(SR)
    gen_kwargs = {"task": "transcribe"}
    if lang:
        gen_kwargs["language"] = lang

    def _call(return_timestamps):
        # tạo dict mới mỗi lần — pipeline có thể sửa dict đầu vào
        return pipe(
            {"array": wav, "sampling_rate": SR},
            return_timestamps=return_timestamps,
            chunk_length_s=30,
            stride_length_s=5,
            generate_kwargs=gen_kwargs,
        )

    for level, flag in (("word", "word"), ("segment", True)):
        try:
            out = _call(flag)
            words = words_from_asr_chunks(out.get("chunks") or [], duration)
            if words:
                return words, level
            logger.warning(f"Whisper ({level}) không trả về từ nào.")
        except Exception as e:
            logger.warning(f"Whisper mức '{level}' lỗi: {e}")
    return [], "none"


def _make_srt_for_job(job: dict, raw_text: str, wav: np.ndarray, srt_opts: dict):
    lang = srt_opts["language"]
    if lang == "auto":
        lang = detect_language(raw_text)
    mono = wav if wav.ndim == 1 else wav.mean(axis=1)
    mono = np.ascontiguousarray(mono, dtype=np.float32)

    t0 = time.time()
    with GEN_LOCK:
        words, level = _transcribe_words(mono, lang)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if words:
        logger.info(f"Whisper (mức {level}): {len(words)} từ (kịch bản {len(raw_text.split())} từ), "
                    f"từ cuối kết thúc ở {words[-1].end:.1f}s / audio dài {len(mono) / SR:.1f}s")
    res = build_srt(raw_text, mono, SR, words, srt_opts["profile"])
    job["srt_bytes"] = res.srt.encode("utf-8")
    job["srt_mode"] = res.mode
    job["srt_coverage"] = round(res.coverage, 3)
    job["srt_cues"] = res.cues
    logger.info(
        f"SRT xong trong {time.time() - t0:.2f}s — {res.cues} dòng, lang={lang}, "
        f"profile={srt_opts['profile']}, chế độ={res.mode} (Whisper mức {level}, khớp {res.coverage:.0%})"
    )


def _run_job(job_id: str, text: str, profile_id: Optional[str],
             raw_text: Optional[str] = None, srt_opts: Optional[dict] = None):
    job = JOBS[job_id]
    job["status"] = "running"
    job["stage"] = "generating"
    logger.info(f"[{job_id}] Bắt đầu tạo giọng nói — {len(text)} ký tự, profile={profile_id or 'mặc định'}")
    try:
        kwargs = {}
        if profile_id:
            p = PROFILES_DIR / f"{profile_id}.pt"
            if not p.exists():
                raise RuntimeError(f"Profile {profile_id} not found")
            kwargs["voice_clone_prompt"] = VoiceClonePrompt.load(str(p))

        job["total"] = 1
        job["done"] = 0
        t0 = time.time()

        with GEN_LOCK:
            _reseed_rng()
            # Gọi 1 lần duy nhất với toàn bộ văn bản — model tự chia nhỏ nội bộ nếu
            # dài, giữ liên tục phong cách tốt hơn tự cắt đoạn rồi gọi rời rạc.
            audio = MODEL.generate(
                text=text,
                num_step=GEN_NUM_STEP,
                speed=GEN_SPEED,
                **kwargs,
            )

        job["done"] = 1
        wav = audio[0]
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().float().numpy()
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.T
            if wav.shape[1] == 1:
                wav = wav[:, 0]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        buf = io.BytesIO()
        sf.write(buf, wav, SR, format="WAV", subtype="PCM_16")
        job["audio_bytes"] = buf.getvalue()
        job["gen_time"] = time.time() - t0

        # Phụ đề: lỗi ở bước này KHÔNG làm hỏng audio — vẫn trả audio, chỉ báo lỗi SRT.
        if srt_opts:
            job["stage"] = "aligning"
            try:
                _make_srt_for_job(job, raw_text or text, wav, srt_opts)
            except Exception as e:
                job["srt_error"] = str(e)
                logger.error(f"[{job_id}] Lỗi tạo SRT: {e}\n{traceback.format_exc()}")

        job["status"] = "done"
        logger.info(f"[{job_id}] Xong trong {time.time() - t0:.2f}s.")
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        logger.error(f"[{job_id}] Lỗi khi tạo giọng nói: {e}\n{traceback.format_exc()}")


@app.get("/health")
def health():
    return {"status": "ok", "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.post("/generate")
async def generate(background_tasks: BackgroundTasks, text: str = Form(...), profile_id: Optional[str] = Form(None),
                   make_srt: bool = Form(False), srt_profile: str = Form("landscape"),
                   language: str = Form("auto")):
    _cleanup_jobs()
    raw_text = text  # giữ nguyên xuống dòng để tách phụ đề theo đoạn
    text = _normalize_text(text)
    if not text:
        raise HTTPException(400, "Văn bản trống")

    srt_opts = None
    if make_srt:
        if srt_profile not in PROFILES:
            raise HTTPException(400, f"srt_profile phải là một trong: {', '.join(PROFILES)}")
        if language not in LANGUAGES:
            raise HTTPException(400, f"language phải là một trong: {', '.join(LANGUAGES)}")
        srt_opts = {"profile": srt_profile, "language": language}

    word_count = len(text.split())
    if word_count > HARD_WORD_LIMIT:
        raise HTTPException(413, f"Văn bản vượt quá {HARD_WORD_LIMIT} từ (hiện tại: {word_count} từ)")

    if profile_id:
        _validate_id(profile_id)
        p = PROFILES_DIR / f"{profile_id}.pt"
        if not p.exists():
            raise HTTPException(404, f"Profile {profile_id} not found")

    if _has_active_job():
        raise HTTPException(429, "Đang có một yêu cầu tạo giọng khác được xử lý, vui lòng đợi rồi thử lại.")

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "pending", "total": 1, "done": 0,
                     "audio_bytes": None, "gen_time": None, "error": None,
                     "created": time.time(), "stage": "pending",
                     "want_srt": bool(srt_opts), "srt_bytes": None, "srt_error": None,
                     "srt_mode": None, "srt_coverage": None, "srt_cues": None,
                     "audio_fetched": False, "srt_fetched": False}
    logger.info(f"[{job_id}] Job mới — {word_count} từ" + (f", kèm SRT {srt_opts}." if srt_opts else "."))
    background_tasks.add_task(_run_job, job_id, text, profile_id, raw_text, srt_opts)
    return {"job_id": job_id, "total_chunks": 1}


@app.get("/generate/{job_id}/status")
def generate_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {"status": job["status"], "total": job["total"], "done": job["done"], "error": job["error"],
            "stage": job.get("stage"),
            "srt": {"requested": job.get("want_srt", False),
                    "ok": job.get("srt_bytes") is not None,
                    "mode": job.get("srt_mode"),
                    "coverage": job.get("srt_coverage"),
                    "cues": job.get("srt_cues"),
                    "error": job.get("srt_error")}}


@app.get("/generate/{job_id}/audio")
def generate_audio(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] == "error":
        raise HTTPException(500, job["error"] or "Lỗi tạo giọng nói")
    if job["status"] != "done":
        raise HTTPException(409, "Job chưa xong")
    data = job["audio_bytes"]
    gen_time = job["gen_time"]
    job["audio_fetched"] = True
    _release_if_done(job_id)  # dọn bộ nhớ khi đã lấy xong audio (và SRT nếu có)
    return Response(content=data, media_type="audio/wav",
                     headers={"X-Gen-Time": f"{gen_time:.2f}"})


@app.get("/generate/{job_id}/srt")
def generate_srt(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job["status"] != "done":
        raise HTTPException(409, "Job chưa xong")
    if job.get("srt_bytes") is None:
        raise HTTPException(404, job.get("srt_error") or "Job này không có phụ đề")
    data = job["srt_bytes"]
    headers = {"X-Srt-Mode": str(job.get("srt_mode")), "X-Srt-Coverage": str(job.get("srt_coverage"))}
    job["srt_fetched"] = True
    _release_if_done(job_id)
    return Response(content=data, media_type="application/x-subrip; charset=utf-8", headers=headers)


@app.get("/profiles")
def list_profiles():
    return _load_index()


@app.get("/profiles/{profile_id}/preview")
def profile_preview(profile_id: str):
    _validate_id(profile_id)
    path = PROFILES_DIR / f"{profile_id}_preview.wav"
    if not path.exists():
        raise HTTPException(404, "Giọng này chưa có bản nghe thử (được tạo trước khi tính năng này ra mắt).")
    return Response(content=path.read_bytes(), media_type="audio/wav")


@app.post("/profiles")
async def create_profile(name: str = Form(...), kind: str = Form("clone"),
                          ref_audio: UploadFile = File(...), ref_text: Optional[str] = Form(None)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Tên giọng nói không được để trống")
    if len(name) > NAME_MAX_LEN:
        raise HTTPException(400, f"Tên giọng nói vượt quá {NAME_MAX_LEN} ký tự")
    if ref_text and len(ref_text) > REF_TEXT_MAX_LEN:
        raise HTTPException(400, f"ref_text vượt quá {REF_TEXT_MAX_LEN} ký tự")

    items = _load_index()
    existing = next((p for p in items if p["name"] == name), None)
    if existing:
        return existing

    if len(items) >= MAX_PROFILES:
        raise HTTPException(429, f"Thư viện đã đạt giới hạn {MAX_PROFILES} giọng nói — hãy xoá bớt giọng cũ trước khi thêm mới.")

    raw = await ref_audio.read()
    if not raw:
        raise HTTPException(400, "File mẫu giọng trống")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File mẫu giọng vượt quá {MAX_UPLOAD_BYTES // (1024*1024)}MB")

    profile_id = uuid.uuid4().hex[:12]
    tmp = DATA_DIR / f"_upload_{profile_id}.wav"
    tmp.write_bytes(raw)

    try:
        # Kiểm tra file có phải audio hợp lệ + thời lượng hợp lý trước khi đưa vào model
        try:
            info = sf.info(str(tmp))
        except Exception:
            raise HTTPException(400, "File mẫu không phải audio hợp lệ (thử .wav, .mp3, .m4a...)")

        if info.duration < MIN_REF_SECONDS:
            raise HTTPException(400, f"Mẫu giọng quá ngắn ({info.duration:.1f}s) — cần ít nhất {MIN_REF_SECONDS}s")
        if info.duration > MAX_REF_SECONDS:
            raise HTTPException(400, f"Mẫu giọng quá dài ({info.duration:.0f}s) — tối đa {MAX_REF_SECONDS}s")

        # Lưu lại một đoạn mẫu ngắn để nghe thử trong thư viện (không lưu toàn bộ file gốc)
        try:
            data, sr = sf.read(str(tmp))
            preview = data[: int(PREVIEW_SECONDS * sr)]
            sf.write(str(PROFILES_DIR / f"{profile_id}_preview.wav"), preview, sr, subtype="PCM_16")
        except Exception as e:
            logger.error(f"Không tạo được bản xem trước cho '{name}': {e}")

        try:
            prompt = MODEL.create_voice_clone_prompt(ref_audio=str(tmp), ref_text=ref_text or None)
            prompt.save(str(PROFILES_DIR / f"{profile_id}.pt"))
        except Exception as e:
            logger.error(f"Lỗi tạo voice clone prompt cho '{name}': {e}\n{traceback.format_exc()}")
            (PROFILES_DIR / f"{profile_id}_preview.wav").unlink(missing_ok=True)
            raise HTTPException(500, f"Không tạo được giọng nói từ mẫu này: {e}")
    finally:
        tmp.unlink(missing_ok=True)

    entry = {"id": profile_id, "name": name, "kind": kind}
    items.append(entry)
    _save_index(items)
    logger.info(f"Đã tạo giọng mới: {name} ({profile_id})")
    return entry


@app.delete("/profiles/{profile_id}")
def delete_profile(profile_id: str):
    _validate_id(profile_id)
    items = _load_index()
    remaining = [p for p in items if p["id"] != profile_id]
    if len(remaining) == len(items):
        raise HTTPException(404, "Not found")
    _save_index(remaining)
    (PROFILES_DIR / f"{profile_id}.pt").unlink(missing_ok=True)
    (PROFILES_DIR / f"{profile_id}_preview.wav").unlink(missing_ok=True)
    logger.info(f"Đã xoá giọng: {profile_id}")
    return {"deleted": profile_id}


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
