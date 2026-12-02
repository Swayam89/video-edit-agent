"""Tool: speech-to-text with word-level timestamps (faster-whisper, runs locally; no audio leaves the machine)."""
import os, threading
_model = None
_lock = threading.Lock()
FILLER_PROMPT = os.environ.get("ASR_PROMPT", "Um, uh, so, like, you know, hmm. Okay, toh, matlab, achha, haan. "
                               "तो, मतलब, अच्छा, हाँ, यानी.")


def _load(size):
    """Fastest available backend: NVIDIA GPU, then Apple Metal, then CPU (int8)."""
    from faster_whisper import WhisperModel
    want = os.environ.get("ASR_DEVICE", "auto")
    tries = [want] if want != "auto" else ["cuda", "mps", "cpu"]
    for dev in tries:
        try:
            if dev == "cuda":
                import ctranslate2
                if ctranslate2.get_cuda_device_count() < 1:
                    continue
            ct = "int8" if dev == "cpu" else "float16"
            return WhisperModel(size, device=dev, compute_type=ct), dev
        except Exception:
            continue
    return WhisperModel(size, device="cpu", compute_type="int8"), "cpu"


def get_model(size=None):
    """Returns a batched pipeline (VAD-chunked, decoded in parallel): ~14x real time on CPU,
    ~29x on Apple Metal in our benchmark on a real classroom recording, vs ~2.6x unbatched."""
    global _model
    size = size or os.environ.get("WHISPER_MODEL", "base")
    with _lock:
        if _model is None or _model[0] != size:
            from faster_whisper import BatchedInferencePipeline
            m, dev = _load(size)
            _model = (size, BatchedInferencePipeline(model=m), dev)
        return _model[1]


def device():
    return _model[2] if _model else None


LANG_MODES = {
    # auto: one language for the file, detected from several stretches (not just the first 30 s, which in a
    #       classroom is often chatter before the lecturer starts)
    "auto": dict(language=None, multilingual=False),
    "en": dict(language="en", multilingual=False),
    # Hindi-English code-switching: re-detect per segment; needs a bigger model to be usable
    "hi-en": dict(language=None, multilingual=True, size=os.environ.get("HINGLISH_MODEL", "small")),
}


def transcribe(path, language=None, size=None, on_words=None, mode=None):
    """path: any audio/video file (decoded by ffmpeg, avoiding PyAV version issues) or a float32 16 kHz array.
    mode: auto | en | hi-en (see LANG_MODES). An explicit `language` overrides the mode."""
    from .ffmpeg_tools import load_pcm
    cfg = dict(LANG_MODES.get(mode or os.environ.get("ASR_MODE", "auto"), LANG_MODES["auto"]))
    if language:
        cfg.update(language=language, multilingual=False)
    size = size or cfg.get("size")
    m = get_model(size)
    audio = load_pcm(path) if isinstance(path, str) else path
    segs, info = m.transcribe(audio, word_timestamps=True, language=cfg["language"],
                              beam_size=int(os.environ.get("ASR_BEAM", "1")), batch_size=int(os.environ.get("ASR_BATCH", "8")),
                              multilingual=cfg["multilingual"],
                              language_detection_segments=4, language_detection_threshold=0.6,
                              initial_prompt=FILLER_PROMPT,
                              # lenient voice-activity detection so quiet student speech is not discarded
                              # (stretches it still skips are caught by the boost-and-re-transcribe loop)
                              vad_filter=True, vad_parameters=dict(threshold=0.3, min_silence_duration_ms=500, speech_pad_ms=300),
                              # noisy classrooms: cap fallback retries and skip hallucinated silences
                              temperature=[0.0, 0.2, 0.4], hallucination_silence_threshold=2.0,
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
                duration=round(float(info.duration), 3), mode=mode or "auto", device=device(),
                model=size or os.environ.get("WHISPER_MODEL", "base"), words=words)
