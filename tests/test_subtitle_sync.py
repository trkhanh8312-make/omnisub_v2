"""Test offline cho backend/subtitle_sync.py (không cần GPU/model).

Chạy:  python -m unittest discover -s tests -v
"""

import os
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import subtitle_sync as su  # noqa: E402

SR = 24000

VI_SCRIPT = (
    "Xin chào các bạn, hôm nay chúng ta cùng tìm hiểu về một chủ đề rất thú vị. "
    "Năm 2025 là năm có nhiều thay đổi lớn! Bạn đã sẵn sàng chưa?\n"
    "Vâng. Chúng ta bắt đầu thôi, và nhớ đăng ký kênh để không bỏ lỡ video mới nhé."
)
EN_SCRIPT = (
    "Hello everyone, welcome back to the channel. Dr. Smith will explain why the price rose 3.5 percent "
    "this year, which surprised almost every analyst in the room. Ready? Let's go."
)


def fake_whisper(script, word_dur=0.30, sentence_pause=0.45, mutate=None):
    """Mô phỏng đầu ra Whisper: từ + mốc thời gian thật. Trả về (chunks, truth_start_by_token_index)."""
    chunks, t, idx = [], 0.5, 0
    for sent in re.split(r"(?<=[.!?])\s+|\n", script):
        for w in sent.split():
            text = mutate(w) if mutate else w
            for piece in (text if isinstance(text, list) else [text]):
                chunks.append({"text": " " + piece, "timestamp": (round(t, 3), round(t + word_dur, 3))})
                t += word_dur
            idx += 1
        t += sentence_pause
    return chunks, t


def synth_wave(segments, sr=SR):
    """segments: [(giây_có_tiếng, giây_lặng), ...] -> wav float32 (tiếng = sóng sin)."""
    parts = []
    for voiced, silent in segments:
        n = int(voiced * sr)
        parts.append(0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / sr).astype(np.float32))
        parts.append(np.zeros(int(silent * sr), dtype=np.float32))
    return np.concatenate(parts)


class TestHelpers(unittest.TestCase):
    def test_timestamp_format(self):
        self.assertEqual(su.format_timestamp(0), "00:00:00,000")
        self.assertEqual(su.format_timestamp(3661.5), "01:01:01,500")
        self.assertEqual(su.format_timestamp(59.9996), "00:01:00,000")   # làm tròn mili giây, không tràn

    def test_detect_language(self):
        self.assertEqual(su.detect_language(VI_SCRIPT), "vi")
        self.assertEqual(su.detect_language(EN_SCRIPT), "en")
        self.assertEqual(su.detect_language("1234 ... !!!"), "en")

    def test_norm_token_ignores_tone_and_punct(self):
        self.assertEqual(su.norm_token("Chào,"), su.norm_token("chao"))
        self.assertEqual(su.norm_token("Đẹp!"), "dep")
        self.assertEqual(su.norm_token("don't"), "dont")

    def test_asr_chunks_none_end_and_multiword(self):
        words = su.words_from_asr_chunks(
            [{"text": " xin chào", "timestamp": (1.0, 2.0)},
             {"text": " bạn", "timestamp": (2.0, None)},
             {"text": " ,", "timestamp": (2.5, 2.6)}],      # chỉ dấu câu -> bỏ
            audio_duration=10.0,
        )
        self.assertEqual([w.text for w in words], ["xin", "chào", "bạn"])
        self.assertAlmostEqual(words[0].start, 1.0)
        self.assertTrue(all(b.start >= a.end - 1e-9 for a, b in zip(words, words[1:])))


class TestSplitScript(unittest.TestCase):
    def check_lines(self, cues, max_chars, max_lines=2):
        for c in cues:
            lines = c.text.split("\n")
            self.assertLessEqual(len(lines), max_lines, c.text)
            for ln in lines:
                self.assertLessEqual(len(ln), max_chars, f"dòng quá dài: {ln!r}")

    def test_landscape_vi(self):
        cues = su.split_script(VI_SCRIPT, 42, 2)
        self.check_lines(cues, 42)
        self.assertGreaterEqual(len(cues), 4)
        self.assertTrue(cues[0].text.startswith("Xin chào"))

    def test_portrait_en_shorter_lines(self):
        cues = su.split_script(EN_SCRIPT, 28, 2)
        self.check_lines(cues, 28)
        joined = " ".join(c.text.replace("\n", " ") for c in cues)
        self.assertIn("Dr. Smith", joined)
        self.assertIn("3.5 percent", joined)
        # "Dr." không được tách câu
        self.assertFalse(any(c.text.rstrip().endswith("Dr.") for c in cues))

    def test_portrait_has_more_cues_than_landscape(self):
        self.assertGreater(len(su.split_script(EN_SCRIPT, 28, 2)), len(su.split_script(EN_SCRIPT, 42, 2)))

    def test_text_preserved(self):
        for width in (42, 28):
            cues = su.split_script(VI_SCRIPT, width, 2)
            out = " ".join(c.text.replace("\n", " ") for c in cues)
            self.assertEqual(su.tokenize(out), su.tokenize(VI_SCRIPT))

    def test_very_long_word_does_not_hang(self):
        cues = su.split_script("a" * 200 + " ngắn.", 28, 2)
        self.assertTrue(cues)


class TestAligned(unittest.TestCase):
    def _run(self, script, profile, mutate=None):
        chunks, end = fake_whisper(script, mutate=mutate)
        duration = end + 0.3
        wav = np.zeros(int(duration * SR), dtype=np.float32)
        words = su.words_from_asr_chunks(chunks, duration)
        return su.build_srt(script, wav, SR, words, profile), duration

    def test_vi_landscape_exact(self):
        res, duration = self._run(VI_SCRIPT, "landscape")
        self.assertEqual(res.mode, "aligned")
        self.assertGreater(res.coverage, 0.95)
        self.assertEqual(su.validate_srt(res.srt, duration), [])
        self.assertIn("\r\n", res.srt)
        self.assertTrue(res.srt.startswith("1\r\n00:00:00,"))   # dòng đầu bắt đầu ở ~0.5s

    def test_first_cue_starts_at_first_word(self):
        res, _ = self._run(VI_SCRIPT, "landscape")
        first_ts = re.search(r"(\d\d:\d\d:\d\d,\d{3}) -->", res.srt).group(1)
        self.assertEqual(first_ts, "00:00:00,500")

    def test_number_read_as_words_and_wrong_tones(self):
        """Whisper đọc '2025' thành nhiều chữ và sai vài dấu -> vẫn khớp, mốc dòng sau không lệch."""
        def mutate(w):
            if w == "2025":
                return ["hai", "nghìn", "không", "trăm", "hai", "mươi", "lăm"]
            return w.replace("ạ", "a").replace("ế", "e")
        # Whisper có thêm 6 từ so với kịch bản
        res, duration = self._run(VI_SCRIPT, "landscape", mutate)
        self.assertEqual(res.mode, "aligned")
        self.assertEqual(su.validate_srt(res.srt, duration), [])
        # dòng cuối phải kết thúc gần cuối audio, không bị kéo lệch vì 6 từ thừa
        last_end = re.findall(r"--> (\d\d:\d\d:\d\d,\d{3})", res.srt)[-1]
        h, m, s_ms = last_end.split(":")
        s, ms = s_ms.split(",")
        last_end_s = int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
        self.assertLess(abs(last_end_s - (duration - 0.3 - 0.45)), 0.5)

    def test_en_portrait(self):
        res, duration = self._run(EN_SCRIPT, "portrait")
        self.assertEqual(res.mode, "aligned")
        self.assertEqual(su.validate_srt(res.srt, duration), [])
        for block in res.srt.strip().split("\r\n\r\n"):
            for ln in block.split("\r\n")[2:]:
                self.assertLessEqual(len(ln), 28)

    def test_timing_accuracy_against_truth(self):
        """Mốc bắt đầu mỗi dòng lệch < 0.2s so với thời điểm từ đầu dòng thực sự được đọc."""
        script = "Một hai ba bốn năm. Sáu bảy tám chín mười. Mười một mười hai."
        chunks, end = fake_whisper(script)
        duration = end + 0.3
        wav = np.zeros(int(duration * SR), dtype=np.float32)
        words = su.words_from_asr_chunks(chunks, duration)
        res = su.build_srt(script, wav, SR, words, "landscape")
        starts = [float(h) * 3600 + float(m) * 60 + float(s.replace(",", "."))
                  for h, m, s in (t.split(":") for t in re.findall(r"^(\d\d:\d\d:\d\d,\d{3}) -->", res.srt, re.M))]
        truth = [c["timestamp"][0] for c in chunks]
        expected = [truth[0], truth[5], truth[10]]
        for got, exp in zip(starts, expected):
            self.assertLess(abs(got - exp), 0.2)


class TestFallback(unittest.TestCase):
    def test_no_words_uses_estimate_and_snaps_to_silence(self):
        # 3 câu, giữa các câu lặng 0.8s
        wav = synth_wave([(2.0, 0.8), (2.2, 0.8), (1.8, 0.3)])
        script = "Câu thứ nhất khá dài đây. Câu thứ hai cũng dài tương tự. Câu số ba nữa đây."
        res = su.build_srt(script, wav, SR, None, "landscape")
        self.assertEqual(res.mode, "estimate")
        self.assertEqual(su.validate_srt(res.srt, len(wav) / SR), [])
        self.assertEqual(res.cues, 3)
        # ranh giới cue 1/2 phải nằm trong khoảng lặng đầu tiên (2.0–2.8s) hoặc sát nó
        ends = re.findall(r"--> (\d\d):(\d\d):(\d\d),(\d{3})", res.srt)
        first_end = int(ends[0][2]) + int(ends[0][3]) / 1000
        self.assertTrue(1.8 <= first_end <= 3.0, first_end)

    def test_garbage_whisper_falls_back(self):
        wav = synth_wave([(3.0, 0.5), (3.0, 0.2)])
        garbage = [{"text": " blah", "timestamp": (i * 0.3, i * 0.3 + 0.25)} for i in range(15)]
        words = su.words_from_asr_chunks(garbage, len(wav) / SR)
        res = su.build_srt("Đây là kịch bản thật hoàn toàn khác. Với câu thứ hai.", wav, SR, words, "portrait")
        self.assertEqual(res.mode, "estimate")
        self.assertEqual(su.validate_srt(res.srt, len(wav) / SR), [])

    def test_empty_script_raises(self):
        with self.assertRaises(ValueError):
            su.build_srt("  ...  ", np.zeros(SR, dtype=np.float32), SR, None, "landscape")


class TestWhisperMissesTail(unittest.TestCase):
    """Lỗi thực tế: Whisper bỏ sót/dừng sớm ở cuối -> các dòng cuối bị dồn vào 1 mốc (end ≤ start)."""

    BASE = ("The quiet room holds a feeling that nobody wants to name, because naming it makes it real and heavy. "
            "You keep scrolling through the same old numbers, hoping that one of them will finally say something kind. ")

    def _setup(self):
        script = " ".join(self.BASE for _ in range(18))
        chunks, end = fake_whisper(script, word_dur=0.28)
        dur = end + 0.5
        wav = synth_wave([(dur - 0.3, 0.3)])
        return script, chunks, dur, wav

    def test_truncated_whisper_still_gives_valid_srt(self):
        script, chunks, dur, wav = self._setup()
        for keep in (1.0, 0.93, 0.80, 0.65):
            words = su.words_from_asr_chunks(chunks[: int(len(chunks) * keep)], dur)
            res = su.build_srt(script, wav, SR, words, "landscape")
            self.assertEqual(su.validate_srt(res.srt, len(wav) / SR), [], f"keep={keep}")

    def test_tail_cues_spread_over_remaining_audio(self):
        script, chunks, dur, wav = self._setup()
        words = su.words_from_asr_chunks(chunks[: int(len(chunks) * 0.85)], dur)
        res = su.build_srt(script, wav, SR, words, "landscape")
        self.assertEqual(res.mode, "aligned")
        ends = [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
                for h, m, s, ms in re.findall(r"--> (\d\d):(\d\d):(\d\d),(\d{3})", res.srt)]
        self.assertGreater(ends[-1], dur - 2.0)            # dòng cuối phải chạm gần hết audio
        starts = [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
                  for h, m, s, ms in re.findall(r"(\d\d):(\d\d):(\d\d),(\d{3}) -->", res.srt)]
        self.assertTrue(all(b > a for a, b in zip(starts, starts[1:])))   # mốc bắt đầu tăng nghiêm ngặt

    def test_words_beyond_audio_are_dropped(self):
        words = su.words_from_asr_chunks(
            [{"text": " ok", "timestamp": (1.0, 1.4)}, {"text": " late", "timestamp": (12.0, 12.5)}], audio_duration=10.0)
        self.assertEqual([w.text for w in words], ["ok"])

    def test_safety_net_falls_back_to_estimate(self):
        """Nếu SRT aligned vẫn bị validate báo lỗi, build_srt phải tự chuyển sang ước lượng chứ không ném lỗi."""
        script, chunks, dur, wav = self._setup()
        words = su.words_from_asr_chunks(chunks, dur)
        orig = su.validate_srt
        calls = {"n": 0}

        def flaky(srt, audio_duration=None):
            calls["n"] += 1
            return ["khối 1: giả lập lỗi"] if calls["n"] == 1 else orig(srt, audio_duration)

        su.validate_srt = flaky
        try:
            res = su.build_srt(script, wav, SR, words, "landscape")
        finally:
            su.validate_srt = orig
        self.assertEqual(res.mode, "estimate")
        self.assertEqual(su.validate_srt(res.srt, len(wav) / SR), [])


class TestBalancedSplitting(unittest.TestCase):
    """Câu dài phải được chia đều, không để mảnh vụn và không kết thúc dòng bằng từ chức năng."""

    LONG = ("Whole communities trade numbers the way runners trade split times, and the person who sat for forty "
            "minutes quietly outranks the person who sat for four. A person who measures stillness trains themselves "
            "to feel stillness as a performance. Ask almost anyone who practices stillness and they will tell you, "
            "without hesitation, that twenty minutes beats ten and an hour beats twenty, as though depth were a "
            "liquid and the practice were a bucket you lower further and further down a well.")

    def test_no_orphan_fragments(self):
        for width in (42, 28):
            for c in su.split_script(self.LONG, width, 2):
                flat = c.text.replace("\n", " ")
                self.assertGreaterEqual(len(flat), 14, f"mảnh vụn ở khung {width}: {flat!r}")

    def test_rarely_ends_with_weak_word(self):
        """Không phải lúc nào cũng tránh được (khung hẹp), nhưng phải hiếm."""
        for width, max_ratio in ((42, 0.08), (28, 0.20)):
            cues = su.split_script(self.LONG, width, 2)
            bad_cue = [c for c in cues if c.text.replace("\n", " ").rstrip()[-1] not in ".!?…"
                       and su._is_weak(c.text.split()[-1])]
            bad_line = [ln for c in cues for ln in c.text.split("\n")[:-1] if su._is_weak(ln.split()[-1])]
            self.assertLessEqual(len(bad_cue), 1, f"cue kết thúc bằng từ yếu (khung {width})")
            self.assertLessEqual(len(bad_line) / max(1, len(cues)), max_ratio, f"dòng 1 kết thúc bằng từ yếu (khung {width}): {bad_line}")

    def test_all_lines_fit_frame(self):
        for width in (42, 28):
            for c in su.split_script(self.LONG * 3, width, 2):
                for ln in c.text.split("\n"):
                    self.assertLessEqual(len(ln), width, ln)

    def test_vi_function_words(self):
        self.assertTrue(su._is_weak("của"))
        self.assertTrue(su._is_weak("The,"))
        self.assertFalse(su._is_weak("kênh"))


class TestRefineAndValidate(unittest.TestCase):
    def test_overlap_and_short_cues_fixed(self):
        cues = [su.Cue("a", 0.0, 1.0, ["a"]), su.Cue("b", 0.8, 0.9, ["b"]), su.Cue("c", 5.0, 5.0, ["c"])]
        su.refine_timings(cues, 6.0)
        self.assertEqual(su.validate_srt(su.format_srt(cues), 6.0), [])
        self.assertGreaterEqual(cues[2].end - cues[2].start, su.MIN_CUE_SECONDS - 1e-9)

    def test_validator_catches_problems(self):
        bad = "1\r\n00:00:02,000 --> 00:00:01,000\r\nx\r\n\r\n2\r\n00:00:00,500 --> 00:00:03,000\r\ny\r\n"
        problems = su.validate_srt(bad)
        self.assertTrue(any("end ≤ start" in p for p in problems))
        self.assertTrue(any("chồng lấn" in p for p in problems))



class TestZeroLengthCue(unittest.TestCase):
    def test_zero_length_words_stay_aligned(self):
        """Whisper trả từ dài 0s dồn cùng mốc -> vẫn phải ra SRT hợp lệ, không rơi về ước lượng."""
        script = "Yes. No. Maybe so, but who can say for certain? Let that sink in, please."
        cues = su.split_script(script, 42, 2)
        words, t = [], 1.0
        for c in cues:
            for w in c.text.split():
                words.append(su.Word(w, t, t))      # toàn bộ từ dài 0s
            t += 0.0
        words.append(su.Word("end", 3.0, 3.2))
        wav = np.zeros(int(5 * SR), dtype=np.float32) + 0.1
        res = su.build_srt(script, wav, SR, words)
        self.assertEqual(su.validate_srt(res.srt, 5.0), [])
        self.assertEqual(res.mode, "aligned")
        self.assertGreater(res.coverage, 0.9)


if __name__ == "__main__":
    unittest.main()
