"""Xuất phụ đề .srt chuẩn từ kịch bản + audio TTS.

Ý tưởng: model TTS chỉ trả về waveform, không có mốc thời gian. Vì vậy:
  1. Tách kịch bản gốc thành các dòng phụ đề (theo khung ngang/dọc).
  2. Lấy mốc thời gian từng từ từ audio cuối cùng (Whisper — làm ở omnisub_server.py).
  3. Khớp từ của Whisper với từ của kịch bản gốc -> mỗi dòng phụ đề có start/end,
     nhưng CHỮ trong SRT vẫn là kịch bản gốc (đúng dấu, đúng số, đúng tên riêng).
  4. Nếu khớp quá ít -> ước lượng theo khoảng lặng + độ dài ký tự (fallback).

File này chỉ dùng thư viện chuẩn + numpy (không cần torch/model) nên test được offline.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger("omnisub")

# ---------------------------------------------------------------- cấu hình khung hình

PROFILES = {
    # khung ngang (YouTube, 16:9): dòng dài hơn
    "landscape": {"max_chars": 42, "max_lines": 2},
    # khung dọc (TikTok / Shorts / Reels, 9:16): dòng ngắn hơn
    "portrait": {"max_chars": 28, "max_lines": 2},
}

LANGUAGES = ("auto", "vi", "en")

MIN_CUE_SECONDS = 0.8     # dòng phụ đề ngắn hơn mức này sẽ được kéo dài (nếu còn chỗ)
LINGER_SECONDS = 0.12     # giữ chữ thêm một chút sau khi hết tiếng cho dễ đọc
MIN_GAP_SECONDS = 0.04    # khoảng hở tối thiểu giữa 2 dòng liên tiếp
HARD_MIN_CUE_SECONDS = 0.30   # mỗi dòng LUÔN có ít nhất ngần này (Whisper hay trả từ dài 0s)
MIN_COVERAGE = 0.60       # tỉ lệ từ kịch bản khớp được với Whisper, dưới mức này -> fallback

# ---------------------------------------------------------------- chuẩn hoá chữ

_VI_ONLY = set(
    "ăâêôơưđĂÂÊÔƠƯĐ"
    "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ"
)

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "inc", "ltd",
    "e.g", "i.e", "u.s", "u.k", "ts", "gs", "pgs", "ths", "tp", "q", "p",
}

_SENTENCE_END = re.compile(r"""([.!?…]+["'”’)\]]*)(\s+)""")
_CLAUSE_PUNCT = ",;:—–-"


def detect_language(text: str) -> str:
    """'vi' nếu kịch bản có chữ cái đặc trưng tiếng Việt, ngược lại 'en'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    vi = sum(1 for c in letters if c in _VI_ONLY)
    return "vi" if vi / len(letters) >= 0.02 else "en"


def _strip_marks(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def norm_token(word: str) -> str:
    """Khoá so khớp: chữ thường, bỏ dấu câu, bỏ dấu thanh (Whisper hay sai dấu)."""
    word = unicodedata.normalize("NFC", word).lower()
    word = "".join(c for c in word if c.isalnum())
    return _strip_marks(word)


def tokenize(text: str) -> List[str]:
    """Tách text thành các khoá so khớp (bỏ token rỗng)."""
    return [t for t in (norm_token(w) for w in text.split()) if t]


# ---------------------------------------------------------------- tách dòng phụ đề

@dataclass
class Cue:
    text: str                       # nội dung hiển thị (có thể có '\n' giữa 2 dòng)
    start: float = 0.0
    end: float = 0.0
    tokens: List[str] = field(default_factory=list)


def _is_abbreviation(chunk_before_punct: str) -> bool:
    words = chunk_before_punct.split()
    if not words:
        return False
    last = words[-1].lower().strip("\"'“‘([")
    return last in _ABBREVIATIONS


def _split_sentences(paragraph: str) -> List[str]:
    parts: List[str] = []
    pos = 0
    for m in _SENTENCE_END.finditer(paragraph):
        punct = m.group(1)
        before = paragraph[pos:m.start()]
        if punct.startswith(".") and len(punct) == 1 and _is_abbreviation(before):
            continue
        parts.append(paragraph[pos:m.end(1)].strip())
        pos = m.end()
    tail = paragraph[pos:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


# Từ chức năng: không nên là từ cuối của một dòng phụ đề (đọc dòng sau mới hiểu nghĩa)
_WEAK = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "from", "by", "with", "into", "onto", "about",
    "and", "or", "but", "nor", "so", "yet", "if", "than", "as", "that", "which", "who", "whom", "whose",
    "my", "your", "his", "her", "its", "our", "their", "this", "these", "those", "is", "are", "was", "were",
    "be", "been", "am", "not", "no", "very", "too", "each", "every",
    "và", "của", "là", "để", "với", "các", "những", "một", "cho", "trong", "ở", "khi", "nếu", "thì", "mà",
    "như", "bởi", "vì", "nhưng", "hoặc", "rằng", "đã", "sẽ", "đang", "cũng", "rất", "từ", "tại", "về",
}


def _is_weak(word: str) -> bool:
    return word.strip(".,;:!?…\"'“”‘’()[]—–-").lower() in _WEAK


def _split_long(sentence: str, limit: int) -> List[str]:
    """Chia câu dài hơn `limit` ký tự thành các đoạn GẦN BẰNG NHAU (không để lại mảnh vụn ở cuối),
    ưu tiên ngắt ở dấu phẩy/chấm phẩy và tránh kết thúc đoạn bằng từ chức năng (the, of, and, của, và…)."""
    words = sentence.split()
    total = len(" ".join(words))
    parts_left = -(-total // limit)          # ceil: số đoạn tối thiểu
    if parts_left <= 1 or len(words) <= 1:
        return [" ".join(words)] if words else []

    out: List[str] = []
    rest = words
    while parts_left > 1 and len(rest) > 1:
        rest_len = len(" ".join(rest))
        target = rest_len / parts_left
        best_k, best_cost, fallback_k = None, None, 1
        for k in range(1, len(rest)):
            l = len(" ".join(rest[:k]))
            if l > limit:
                break
            fallback_k = k
            if len(" ".join(rest[k:])) > limit * (parts_left - 1):
                continue                      # phần còn lại sẽ không vừa -> không chọn điểm cắt này
            cost = abs(l - target)
            last = rest[k - 1]
            if last[-1] in ",;:—–" or last[-1] in ".!?…":
                cost -= 6
            if _is_weak(last):
                cost += 20
            if best_cost is None or cost < best_cost:
                best_k, best_cost = k, cost
        k = best_k if best_k is not None else fallback_k
        out.append(" ".join(rest[:k]))
        rest = rest[k:]
        parts_left -= 1
    tail = " ".join(rest)
    if tail:
        out.extend(_split_long(tail, limit) if len(tail) > limit and len(rest) > 1 else [tail])
    return out


def _wrap_two_lines(text: str, max_chars: int, max_lines: int) -> str:
    """Ngắt `text` thành tối đa `max_lines` dòng, mỗi dòng ≤ max_chars, cân đối hai dòng."""
    text = " ".join(text.split())
    if len(text) <= max_chars or max_lines < 2:
        return text
    words = text.split(" ")
    best: Optional[Tuple[float, str]] = None
    for k in range(1, len(words)):
        l1, l2 = " ".join(words[:k]), " ".join(words[k:])
        if len(l1) > max_chars or len(l2) > max_chars:
            continue
        cost = abs(len(l1) - len(l2))
        if l1[-1] in _CLAUSE_PUNCT + ".!?…":   # ưu tiên ngắt sau dấu câu
            cost -= 6
        if _is_weak(words[k - 1]):              # tránh dòng 1 kết thúc bằng 'the', 'of', 'and'...
            cost += 60
        if best is None or cost < best[0]:
            best = (cost, l1 + "\n" + l2)
    if best:
        return best[1]
    # có từ quá dài: ngắt gần giữa
    mid = len(words) // 2
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def _wrappable(text: str, max_chars: int, max_lines: int) -> bool:
    """Đoạn `text` có ngắt được thành ≤ max_lines dòng, mỗi dòng ≤ max_chars không?"""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return True
    if max_lines < 2:
        return False
    words = text.split(" ")
    return any(len(" ".join(words[:k])) <= max_chars and len(" ".join(words[k:])) <= max_chars
               for k in range(1, len(words)))


def _ensure_wrappable(piece: str, max_chars: int, max_lines: int) -> List[str]:
    """Nếu đoạn không ngắt dòng vừa khung (do độ dài từ không may), chia nhỏ tiếp."""
    if _wrappable(piece, max_chars, max_lines) or len(piece.split()) <= 1:
        return [piece]
    smaller = _split_long(piece, max(max_chars, int(len(piece) * 0.62)))
    if len(smaller) <= 1:
        return [piece]
    out: List[str] = []
    for part in smaller:
        out.extend(_ensure_wrappable(part, max_chars, max_lines))
    return out


def split_script(text: str, max_chars: int = 42, max_lines: int = 2) -> List[Cue]:
    """Tách kịch bản gốc thành các dòng phụ đề.

    Quy tắc: mỗi câu là một dòng phụ đề nếu vừa khung; câu dài được cắt ở dấu phẩy
    (hoặc khoảng trắng); mảnh quá ngắn được gộp với mảnh kề bên nếu vẫn vừa khung.
    """
    limit = max_chars * max_lines
    pieces: List[str] = []
    for para in re.split(r"[\r\n]+", text):
        para = para.strip()
        if not para:
            continue
        for sent in _split_sentences(para):
            sent = " ".join(sent.split())
            parts = [sent] if len(sent) <= limit else _split_long(sent, limit)
            for part in parts:
                pieces.extend(_ensure_wrappable(part, max_chars, max_lines))

    # gộp mảnh quá ngắn (vd "Vâng." / "Yes.") vào mảnh trước nếu còn vừa khung
    merged: List[str] = []
    for p in pieces:
        if merged and len(p) < 8 and len(merged[-1]) + 1 + len(p) <= limit:
            merged[-1] = merged[-1] + " " + p
        elif merged and len(merged[-1]) < 8 and len(merged[-1]) + 1 + len(p) <= limit:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)

    cues = []
    for p in merged:
        toks = tokenize(p)
        if not toks:      # mảnh chỉ có dấu câu -> không đọc ra tiếng, bỏ
            continue
        cues.append(Cue(text=_wrap_two_lines(p, max_chars, max_lines), tokens=toks))
    return cues


# ---------------------------------------------------------------- khớp từ Whisper <-> kịch bản

@dataclass
class Word:
    text: str
    start: float
    end: float


def words_from_asr_chunks(chunks: Sequence[dict], audio_duration: float) -> List[Word]:
    """Đổi kết quả pipeline ASR (`chunks`: [{'text', 'timestamp': (s, e)}]) thành danh sách Word.

    Hoạt động cho cả mức từ lẫn mức đoạn: nếu một chunk chứa nhiều từ thì chia đều
    thời gian của chunk theo độ dài ký tự."""
    words: List[Word] = []
    for ch in chunks:
        ts = ch.get("timestamp") or (None, None)
        s, e = ts[0], ts[1]
        toks = [w for w in (ch.get("text") or "").split() if norm_token(w)]
        if not toks or s is None:
            continue
        if s >= audio_duration:       # timestamp vượt quá audio (hay gặp ở đoạn cuối) -> bỏ
            continue
        if e is None or e < s:        # Whisper đôi khi trả None ở từ cuối
            e = min(audio_duration, s + 0.4)
        e = min(e, audio_duration)
        weights = [max(1, len(norm_token(w))) for w in toks]
        total = float(sum(weights))
        t = s
        for w, wt in zip(toks, weights):
            dur = (e - s) * wt / total
            words.append(Word(w, t, t + dur))
            t += dur
    # đảm bảo tăng dần
    prev = 0.0
    for w in words:
        w.start = max(w.start, prev)
        w.end = max(w.end, w.start)
        prev = w.end
    return words


def _interpolate_token_times(
    script_tokens: List[str],
    anchors: dict,               # chỉ số token kịch bản -> (start, end)
    span: Tuple[float, float],
) -> List[Tuple[float, float]]:
    """Gán (start, end) cho mọi token kịch bản: token có mỏ neo lấy đúng thời gian Whisper,
    token không khớp được nội suy theo độ dài ký tự trong khoảng giữa hai mỏ neo."""
    n = len(script_tokens)
    times: List[Optional[Tuple[float, float]]] = [None] * n
    for i, t in anchors.items():
        times[i] = t

    idx = sorted(anchors)
    bounds = [(-1, span[0])] + [(i, anchors[i][1]) for i in idx] + [(n, span[1])]
    # xét từng khoảng trống giữa hai mỏ neo
    for (i0, t0), (i1, t1) in zip(bounds[:-1], bounds[1:]):
        gap = list(range(i0 + 1, i1))
        if not gap:
            continue
        # Mỏ neo kế tiếp bắt đầu lúc anchors[i1][0] (nếu có) chứ không phải end của nó
        t_hi = anchors[i1][0] if i1 in anchors else t1
        t_hi = max(t_hi, t0)
        weights = [max(1, len(script_tokens[k])) for k in gap]
        total = float(sum(weights))
        cur = t0
        for k, w in zip(gap, weights):
            d = (t_hi - t0) * w / total
            times[k] = (cur, cur + d)
            cur += d
    return [t if t is not None else (span[0], span[0]) for t in times]


def align_with_words(
    cues: List[Cue], words: List[Word], audio_duration: float,
    voiced: Optional[Tuple[float, float]] = None,
) -> float:
    """Gán start/end cho từng cue dựa trên từ Whisper. Trả về tỉ lệ khớp (0..1).

    `voiced` = (giây bắt đầu có tiếng, giây hết tiếng) đo từ chính audio. Dùng để rải các dòng
    chưa khớp được ở ĐẦU/CUỐI: nếu Whisper bỏ sót hoặc dừng sớm ở cuối thì các dòng đuôi vẫn được
    chia đều trên phần audio còn lại, thay vì bị dồn vào một mốc (độ dài 0)."""
    script_tokens: List[str] = []
    owner: List[int] = []
    for ci, c in enumerate(cues):
        script_tokens.extend(c.tokens)
        owner.extend([ci] * len(c.tokens))
    if not script_tokens or not words:
        return 0.0

    asr_keys = [norm_token(w.text) for w in words]
    sm = difflib.SequenceMatcher(None, script_tokens, asr_keys, autojunk=False)
    anchors = {}
    matched = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            anchors[a + k] = (words[b + k].start, words[b + k].end)
            matched += 1
    coverage = matched / len(script_tokens)

    if voiced and voiced[1] > voiced[0]:
        # đầu/cuối: lấy theo đoạn có tiếng thật, nhưng không hẹp hơn vùng Whisper đã nghe được
        lo = min(voiced[0], words[0].start)
        hi = min(audio_duration, max(voiced[1], words[-1].end))
    else:
        lo = words[0].start
        hi = min(audio_duration, max(words[-1].end, words[0].start))
    span = (lo, hi)
    times = _interpolate_token_times(script_tokens, anchors, span)

    first: dict = {}
    last: dict = {}
    for ti, ci in enumerate(owner):
        first.setdefault(ci, ti)
        last[ci] = ti
    for ci, c in enumerate(cues):
        c.start = times[first[ci]][0]
        c.end = times[last[ci]][1]
    return coverage


# ---------------------------------------------------------------- fallback: khoảng lặng + tỉ lệ ký tự

def _silence_map(wav, sr: int, frame_ms: int = 20, thresh_db: float = -45.0):
    """Trả về (voiced_start, voiced_end, [(sil_start, sil_end), ...]) — dùng numpy thuần."""
    import numpy as np

    x = np.asarray(wav, dtype=np.float32)
    hop = max(1, int(sr * frame_ms / 1000))
    n = len(x) // hop
    if n == 0:
        return 0.0, len(x) / float(sr), []
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    voiced = db > thresh_db
    if not voiced.any():
        return 0.0, len(x) / float(sr), []
    first = int(np.argmax(voiced))
    lastv = n - 1 - int(np.argmax(voiced[::-1]))
    sils = []
    i = first
    while i <= lastv:
        if not voiced[i]:
            j = i
            while j <= lastv and not voiced[j]:
                j += 1
            if (j - i) * frame_ms >= 250:
                sils.append((i * frame_ms / 1000.0, j * frame_ms / 1000.0))
            i = j
        else:
            i += 1
    return first * frame_ms / 1000.0, (lastv + 1) * frame_ms / 1000.0, sils


def align_by_estimate(cues: List[Cue], wav, sr: int) -> None:
    """Chia thời lượng có tiếng theo độ dài ký tự, rồi gần ranh giới nào sát khoảng lặng
    (±0.5s) thì kéo về giữa khoảng lặng đó."""
    duration = len(wav) / float(sr)
    v0, v1, sils = _silence_map(wav, sr)
    if v1 <= v0:
        v0, v1 = 0.0, duration
    weights = [max(1, sum(len(t) for t in c.tokens)) for c in cues]
    total = float(sum(weights))
    bounds = [v0]
    acc = 0.0
    for w in weights[:-1]:
        acc += w
        b = v0 + (v1 - v0) * acc / total
        near = [(abs((s + e) / 2 - b), (s + e) / 2) for s, e in sils if abs((s + e) / 2 - b) <= 0.5]
        if near:
            b = min(near)[1]
        bounds.append(b)
    bounds.append(v1)
    prev = v0
    for i, c in enumerate(cues):
        c.start = max(prev, bounds[i])
        c.end = max(c.start, bounds[i + 1])
        prev = c.end


# ---------------------------------------------------------------- làm sạch mốc thời gian

def refine_timings(cues: List[Cue], audio_duration: float) -> None:
    """Đảm bảo: tăng dần, không chồng lấn, dòng ngắn được kéo dài, không vượt hết audio."""
    n = len(cues)

    # Lượt xuôi: tăng dần, và mỗi dòng có ít nhất HARD_MIN_CUE_SECONDS. Dòng bị Whisper cho
    # độ dài 0s (hoặc dồn cùng một mốc với dòng sau) được đẩy các dòng sau lùi nhẹ thay vì bị
    # coi là SRT lỗi.
    prev_end = None
    for c in cues:
        floor = 0.0 if prev_end is None else prev_end + MIN_GAP_SECONDS
        c.start = max(c.start, floor, 0.0)
        c.end = max(c.end, c.start + HARD_MIN_CUE_SECONDS)
        prev_end = c.end

    # Lượt ngược: nếu bị đẩy quá hết audio thì kéo ngược về cho vừa.
    limit = audio_duration
    for c in reversed(cues):
        c.end = min(c.end, limit)
        c.start = min(c.start, max(0.0, c.end - HARD_MIN_CUE_SECONDS))
        limit = c.start - MIN_GAP_SECONDS

    for i, c in enumerate(cues):
        nxt_start = cues[i + 1].start if i + 1 < n else audio_duration
        ceiling = max(c.start, nxt_start - MIN_GAP_SECONDS) if i + 1 < n else audio_duration
        c.end = min(c.end + LINGER_SECONDS, ceiling)
        if c.end - c.start < MIN_CUE_SECONDS:
            c.end = min(c.start + MIN_CUE_SECONDS, ceiling)
        c.end = min(max(c.end, c.start), audio_duration)


# ---------------------------------------------------------------- xuất / kiểm tra SRT

def format_timestamp(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_srt(cues: List[Cue]) -> str:
    """SRT chuẩn: số thứ tự, 'HH:MM:SS,mmm --> HH:MM:SS,mmm', nội dung, dòng trống.
    Xuống dòng CRLF cho tương thích tối đa (CapCut, Premiere, trình phát trên Windows)."""
    blocks = []
    for i, c in enumerate(cues, 1):
        text = c.text.replace("\r", "").strip()
        blocks.append(f"{i}\r\n{format_timestamp(c.start)} --> {format_timestamp(c.end)}\r\n{text.replace(chr(10), chr(13) + chr(10))}\r\n")
    return "\r\n".join(blocks)


_TS_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def validate_srt(srt: str, audio_duration: Optional[float] = None) -> List[str]:
    """Trả về danh sách lỗi (rỗng = hợp lệ)."""
    problems: List[str] = []
    blocks = [b for b in re.split(r"(?:\r?\n){2,}", srt.strip()) if b.strip()]
    prev_end = -1.0
    for expect, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if len(lines) < 3:
            problems.append(f"khối {expect}: thiếu dòng")
            continue
        if lines[0].strip() != str(expect):
            problems.append(f"khối {expect}: số thứ tự sai ({lines[0]!r})")
        m = _TS_RE.match(lines[1].strip())
        if not m:
            problems.append(f"khối {expect}: dòng thời gian sai ({lines[1]!r})")
            continue
        g = list(map(int, m.groups()))
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        if end <= start:
            problems.append(f"khối {expect}: end ≤ start")
        if start < prev_end - 1e-6:
            problems.append(f"khối {expect}: chồng lấn với khối trước")
        if audio_duration is not None and end > audio_duration + 0.01:
            problems.append(f"khối {expect}: vượt quá thời lượng audio")
        prev_end = end
    return problems


# ---------------------------------------------------------------- điểm vào chính

@dataclass
class SrtResult:
    srt: str
    mode: str            # "aligned" | "estimate"
    coverage: float      # tỉ lệ từ khớp với Whisper (0 nếu fallback)
    cues: int


def build_srt(
    script: str,
    wav,
    sr: int,
    words: Optional[List[Word]],
    profile: str = "landscape",
) -> SrtResult:
    """Ghép toàn bộ: tách dòng -> khớp với `words` (nếu có) -> fallback -> làm sạch -> SRT."""
    prof = PROFILES.get(profile, PROFILES["landscape"])
    cues = split_script(script, prof["max_chars"], prof["max_lines"])
    if not cues:
        raise ValueError("Kịch bản không có chữ nào để làm phụ đề")
    duration = len(wav) / float(sr)

    v0, v1, _ = _silence_map(wav, sr)
    voiced = (v0, v1) if v1 > v0 else None

    mode, coverage = "estimate", 0.0
    if words:
        coverage = align_with_words(cues, words, duration, voiced)
        if coverage >= MIN_COVERAGE:
            mode = "aligned"
    if mode != "aligned":
        align_by_estimate(cues, wav, sr)
        coverage = 0.0 if not words else coverage

    refine_timings(cues, duration)
    srt = format_srt(cues)
    problems = validate_srt(srt, duration)

    if problems and mode == "aligned":
        # Lưới an toàn: mốc từ Whisper cho ra SRT lỗi -> làm lại bằng ước lượng thay vì mất file
        logger.warning(f"SRT aligned không hợp lệ (khớp {coverage:.0%}), chuyển sang ước lượng: "
                       + "; ".join(problems[:5]))
        for c in cues:
            c.start = c.end = 0.0
        align_by_estimate(cues, wav, sr)
        refine_timings(cues, duration)
        srt = format_srt(cues)
        problems = validate_srt(srt, duration)
        mode = "estimate"

    if problems:
        raise RuntimeError("SRT không hợp lệ: " + "; ".join(problems[:5]))
    return SrtResult(srt=srt, mode=mode, coverage=coverage, cues=len(cues))
