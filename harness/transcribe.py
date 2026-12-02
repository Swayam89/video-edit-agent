"""Tool: speech-to-text with word-level timestamps (faster-whisper, runs locally; no audio leaves the machine)."""
import os, subprocess, threading
import numpy as np
_model = None
_lock = threading.Lock()

# Prompts steer spelling and script. The English prompt has no Hindi in it (a Devanagari prompt pushes
# Whisper into Devanagari even for English speech); the Hinglish prompt is romanised so code-switched
# lectures come out as readable "toh agar board ke..." text that students actually write.
PROMPTS = {
    "en": "Um, uh, so, like, you know. Okay, so today in class we will discuss the following topics.",
    "hi-en": "Toh, matlab, achha, haan. Okay so aaj class mein hum discuss karenge ki company ka board kaise kaam karta hai.",
}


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


def default_model():
    return os.environ.get("WHISPER_MODEL", "small")


def get_model(size=None):
    """Returns a batched pipeline (VAD-chunked, decoded in parallel): ~14x real time on CPU,
    ~29x on Apple Metal in our benchmark on a real classroom recording, vs ~2.6x unbatched."""
    global _model
    size = size or default_model()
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
    # Hindi-English code-switching: romanised Hinglish output via an English-script decode + Hinglish prompt
    "hi-en": dict(language="en", multilingual=False, size=os.environ.get("HINGLISH_MODEL")),
}


def clean_for_asr(path):
    """Far-field classroom audio -> cleaner input for the recogniser only (the acoustic measurements
    elsewhere use the raw audio): band-limit to speech, denoise, and even out loudness so a lecturer
    walking away from the mic doesn't fade below what the model can hear."""
    from .ffmpeg_tools import FFMPEG
    p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
                        "-af", "highpass=f=80,lowpass=f=7600,afftdn=nf=-30,dynaudnorm=f=250:g=15:p=0.9",
                        "-f", "s16le", "-"], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        from .ffmpeg_tools import load_pcm
        return load_pcm(path)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(path, language=None, size=None, on_words=None, mode=None):
    """path: any audio/video file or a float32 16 kHz array.
    mode: auto | en | hi-en (see LANG_MODES). An explicit `language` overrides the mode."""
    mode = mode or os.environ.get("ASR_MODE", "auto")
    if language == "hi-en":  # a previous result's language label, not a Whisper language code
        mode, language = "hi-en", None
    m = get_model(size or LANG_MODES.get(mode, {}).get("size"))
    audio = clean_for_asr(path) if isinstance(path, str) else path
    if mode == "auto" and not language:
        # Indian classrooms code-switch: if the lecture is detected as Hindi (or another Indic language),
        # transcribe it as romanised Hinglish, which our tests show is far more accurate than either
        # Devanagari decoding or forcing English on the same audio.
        try:
            lang, prob, _ = m.model.detect_language(audio, language_detection_segments=4)
        except Exception:
            lang, prob = None, 0.0
        if lang in ("hi", "ur", "mr", "pa", "bn", "gu", "ne"):
            mode = "hi-en"
        elif lang:
            language = lang
    cfg = dict(LANG_MODES.get(mode, LANG_MODES["auto"]))
    if language and mode != "hi-en":
        cfg.update(language=language, multilingual=False)
    size = size or cfg.get("size")
    m = get_model(size)
    lang = cfg["language"]
    prompt = PROMPTS["hi-en"] if mode == "hi-en" else (PROMPTS["en"] if lang in (None, "en") else None)
    segs, info = m.transcribe(audio, word_timestamps=True, language=lang,
                              beam_size=int(os.environ.get("ASR_BEAM", "5")), batch_size=int(os.environ.get("ASR_BATCH", "8")),
                              multilingual=cfg["multilingual"],
                              language_detection_segments=4, language_detection_threshold=0.6,
                              initial_prompt=prompt,
                              # stop the repetition loops seen on noisy far-field audio ("gegegege...")
                              repetition_penalty=1.15, no_repeat_ngram_size=4, compression_ratio_threshold=2.2,
                              # lenient voice-activity detection so quiet student speech is not discarded
                              # (stretches it still skips are caught by the boost-and-re-transcribe loop)
                              vad_filter=True, vad_parameters=dict(threshold=0.3, min_silence_duration_ms=500, speech_pad_ms=300),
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
    return dict(language="hi-en" if mode == "hi-en" else info.language, language_prob=round(float(info.language_probability), 3),
                duration=round(float(info.duration), 3), mode=mode, device=device(),
                model=size or default_model(), words=words)
