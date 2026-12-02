"""Tool: speech-to-text with word-level timestamps (faster-whisper, runs locally; no audio leaves the machine)."""
import os, threading
_model = None
_lock = threading.Lock()
FILLER_PROMPT = os.environ.get("ASR_PROMPT", "Um, uh, so, like, you know, hmm. Okay, toh, matlab, achha, haan. "
                               "तो, मतलब, अच्छा, हाँ, यानी.")


def get_model(size=None):
    global _model
    size = size or os.environ.get("WHISPER_MODEL", "base")
    with _lock:
        if _model is None or _model[0] != size:
            from faster_whisper import WhisperModel
            _model = (size, WhisperModel(size, device="cpu", compute_type="int8"))
        return _model[1]


def transcribe(path, language=None, size=None, on_words=None):
    """path: any audio/video file (decoded by ffmpeg, avoiding PyAV version issues) or a float32 16 kHz array."""
    from .ffmpeg_tools import load_pcm
    m = get_model(size)
    audio = load_pcm(path) if isinstance(path, str) else path
    # multilingual=True re-detects the language per segment, so Hindi-English code-switching
    # (common in Indian classrooms) is followed instead of being locked to the first 30 s.
    segs, info = m.transcribe(audio, word_timestamps=True, language=language, beam_size=5,
                              multilingual=language is None and os.environ.get("ASR_MULTILINGUAL", "1") == "1",
                              initial_prompt=FILLER_PROMPT, vad_filter=False,
                              condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            if t:
                words.append(dict(w=t, start=round(w.start, 3), end=round(w.end, 3), p=round(float(w.probability), 3)))
        if on_words:
            on_words(words)
    return dict(language=info.language, language_prob=round(float(info.language_probability), 3),
                duration=round(float(info.duration), 3), model=size or os.environ.get("WHISPER_MODEL", "base"),
                words=words)
