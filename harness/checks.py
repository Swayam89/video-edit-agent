"""Verifier: inspects a rendered file the way a human editor would, and returns machine-readable
failures that the loop knows how to fix."""
import difflib, re, statistics
from . import ffmpeg_tools as ft
from .planner import norm

LUFS_TARGET, LUFS_TOL, PEAK_MAX = -16.0, 2.0, -0.9


def check_render(out_path, expected_dur, platform, captions, out_words, transcribe_fn=None):
    P = ft.PLATFORMS[platform]
    res = []
    info = ft.probe(out_path)
    d = info["duration"]
    res.append(dict(name="duration", ok=abs(d - expected_dur) <= 0.6,
                    detail=f"rendered {d:.2f}s, plan {expected_dur:.2f}s"))
    res.append(dict(name="platform_length", ok=d <= P["max_s"] + 0.5,
                    detail=f"{d:.1f}s vs max {P['max_s']}s for {platform}"))
    res.append(dict(name="resolution", ok=(info["width"], info["height"]) in [(P["w"], P["h"]), (P["w"] // 2 // 2 * 2, P["h"] // 2 // 2 * 2)],
                    detail=f"{info['width']}x{info['height']} vs {P['w']}x{P['h']}"))
    L = ft.loudness_stats(out_path)
    peak = L["true_peak"] if L["true_peak"] is not None else L["max_volume"]
    res.append(dict(name="audio_clipping", ok=peak is not None and peak <= PEAK_MAX,
                    detail=f"true peak {peak} dBFS (max {PEAK_MAX})", value=peak))
    lufs = L["lufs"]
    res.append(dict(name="loudness", ok=lufs is not None and abs(lufs - LUFS_TARGET) <= LUFS_TOL,
                    detail=f"{lufs} LUFS (target {LUFS_TARGET}±{LUFS_TOL})", value=lufs))
    # caption hygiene
    overl = sum(1 for a, b in zip(captions, captions[1:]) if b["start"] < a["end"] - 1e-3)
    outside = sum(1 for c in captions if c["end"] > d + 0.3)
    fast = [c["text"] for c in captions if len(c["text"]) / max(0.2, c["end"] - c["start"]) > 25]
    res.append(dict(name="caption_layout", ok=overl == 0 and outside == 0,
                    detail=f"{overl} overlaps, {outside} past end, {len(fast)} fast (>25 cps)"))
    # caption sync: re-listen to the OUTPUT and compare against what the captions claim
    if transcribe_fn:
        if d <= 150:
            heard = transcribe_fn(out_path)
            sampled = "whole output"
        else:  # long outputs: spot-check 6 windows spread across the video instead of re-transcribing all of it
            pcm = ft.load_pcm(out_path)
            wins = [round(x, 2) for x in [i * (d - 20) / 5 for i in range(6)]]
            heard = []
            for t0 in wins:
                for w in transcribe_fn(pcm[int(t0 * 16000): int((t0 + 20) * 16000)]):
                    heard.append(dict(w, start=w["start"] + t0, end=w["end"] + t0))
            out_words = [w for w in out_words if any(t0 + 1 <= w["start"] <= t0 + 19 for t0 in wins)]
            sampled = f"6 x 20 s windows"
        a = [norm(w["w"]) for w in out_words]
        b = [norm(w["w"]) for w in heard]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        drifts, matched = [], 0
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                matched += 1
                drifts.append(heard[blk.b + k]["start"] - out_words[blk.a + k]["start"])
        word_cover = matched / max(1, len(a))
        # Romanised Hinglish has no fixed spelling ("hai"/"he", "toh"/"to"), so also compare consonant
        # skeletons of the whole text; timing is still judged on the exactly-matched words.
        skel = lambda ws: re.sub(r"(.)\1+", r"\1", re.sub(r"[^a-z0-9ऀ-ॿ]|[aeiouy]", "", " ".join(ws)))
        text_sim = difflib.SequenceMatcher(None, skel(a), skel(b), autojunk=False).ratio() if a and b else 0.0
        cover = max(word_cover, text_sim)
        med = statistics.median(drifts) if drifts else 0.0
        res.append(dict(name="caption_sync", ok=cover >= 0.75 and abs(med) <= 0.2 and len(drifts) >= 3,
                        detail=f"captions match what is heard: {word_cover:.0%} exact words, {text_sim:.0%} spelling-tolerant "
                               f"({sampled}); median drift {med:+.3f}s over {len(drifts)} words",
                        value=med, coverage=round(cover, 3)))
    return res
