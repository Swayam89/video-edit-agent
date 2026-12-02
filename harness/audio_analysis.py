"""Tool: classroom audio analysis. Finds speech that is much quieter than the main speaker
(typically a student asking from the back of the room) and decides, from measured signal-to-noise
ratio, whether it can be recovered by boosting or must be removed.

Fairness: the audible/inaudible decision uses ONLY acoustic level vs. room noise. It never uses ASR
confidence, which is known to be lower for some accents, so an accented student is not more likely
to be cut out."""
import numpy as np

HOP = 0.01


def to_db(rms):
    return 20 * np.log10(np.maximum(rms, 1e-6))


def noise_floor_db(db):
    return float(np.percentile(db, 10))


def span_level_db(db, start, end):
    a, b = int(start / HOP), max(int(start / HOP) + 1, int(end / HOP))
    seg = db[a:b]
    return float(np.percentile(seg, 90)) if len(seg) else -120.0


def analyze_units(units, rms, faint_drop_db=10.0, min_snr_db=10.0):
    """Annotate each unit with level_db, rel_db (vs. main speaker), snr_db and a speech class:
    main | faint_recoverable | faint_inaudible."""
    db = to_db(rms)
    floor = noise_floor_db(db)
    levels = [span_level_db(db, u["start"], u["end"]) for u in units]
    ref = float(np.median(levels)) if levels else -20.0
    for u, L in zip(units, levels):
        u["level_db"], u["rel_db"], u["snr_db"] = round(L, 1), round(L - ref, 1), round(L - floor, 1)
        if L - ref > -faint_drop_db:
            u["speech"] = "main"
        elif L - floor >= min_snr_db:
            u["speech"] = "faint_recoverable"
            u["boost_db"] = round(min(30.0, ref - L), 1)
        else:
            u["speech"] = "faint_inaudible"
    return dict(noise_floor_db=round(floor, 1), main_level_db=round(ref, 1), min_snr_db=min_snr_db,
                faint_drop_db=faint_drop_db)


def classify_words(words, rms, faint_drop_db=10.0, min_run_words=3, min_run_s=0.8):
    """Per-word loudness class, so a quiet question that the transcriber glued onto the lecturer's
    answer is still split off. Short faint blips (a soft word) are smoothed back to the lecturer."""
    db = to_db(rms)
    lv = [span_level_db(db, w["start"], max(w["end"], w["start"] + 0.05)) for w in words]
    ref = float(np.median(lv)) if lv else -20.0
    cls = ["faint" if L < ref - faint_drop_db else "main" for L in lv]
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and cls[j] == cls[i]:
            j += 1
        if cls[i] == "faint" and (j - i < min_run_words and words[j - 1]["end"] - words[i]["start"] < min_run_s):
            for k in range(i, j):
                cls[k] = "main"
        i = j
    for w, c, L in zip(words, cls, lv):
        w["cls"], w["level_db"] = c, round(L, 1)
    return ref


def untranscribed_speech(words, rms, duration, faint_drop_db=10.0, min_snr_db=10.0, min_voiced_s=0.4):
    """Regions with voice energy but no transcribed words (e.g. a question too quiet for the
    transcriber). They are never kept (only transcribed words are), and they get a visible marker."""
    db = to_db(rms)
    floor = noise_floor_db(db)
    ref = float(np.median([w.get("level_db", -20) for w in words])) if words else -20.0
    out, edges = [], [0.0] + [x for w in words for x in (w["start"], w["end"])] + [duration]
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a < 0.6:
            continue
        lo, hi = int(a / HOP) + 5, int(b / HOP) - 5
        seg = db[lo:hi]
        voiced = seg > floor + 6
        if voiced.sum() * HOP < min_voiced_s:
            continue
        idx = np.where(voiced)[0]
        L = float(np.percentile(seg[voiced], 90))
        if L > ref - faint_drop_db:
            continue  # loud non-speech (applause, chair noise) or music: not a question
        out.append(dict(start=round(a + (lo - int(a / HOP) + idx[0]) * HOP, 2), end=round(a + (lo - int(a / HOP) + idx[-1]) * HOP, 2),
                        level_db=round(L, 1), snr_db=round(L - floor, 1),
                        audible=bool(L - floor >= min_snr_db)))
    return out


def recover_faint_speech(words, pcm, regions, transcribe_fn, sr=16000, min_words=2):
    """The 'make it heard' loop: a faint stretch the transcriber skipped is boosted to the lecturer's
    level and transcribed again on its own. If real words come back, they are inserted as audience
    speech (to be kept, boosted and captioned); otherwise the stretch stays removed and marked.
    Decision input is acoustic SNR (already >= threshold for `regions`); ASR confidence is not used."""
    recovered = []
    for r in regions:
        if not r.get("audible"):
            continue
        a, b = max(0, int((r["start"] - 0.25) * sr)), min(len(pcm), int((r["end"] + 0.25) * sr))
        clip = pcm[a:b].copy()
        peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
        if peak <= 0:
            continue
        clip = (clip * (0.5 / peak)).astype(np.float32)
        try:
            got = transcribe_fn(clip)
        except Exception:
            continue
        off = a / sr
        new = [dict(w=w["w"], start=round(w["start"] + off, 3), end=round(w["end"] + off, 3), p=w.get("p", 0.5),
                    cls="faint", level_db=r["level_db"], recovered=True)
               for w in got if r["start"] - 0.3 <= w["start"] + off <= r["end"] + 0.3]
        if len(new) >= min_words:
            words.extend(new)
            r["recovered_words"] = len(new)
            recovered.append(r)
    words.sort(key=lambda w: w["start"])
    return recovered


def isolate_fillers(words, units, rms, quiet_frac=0.4):
    """Keep a filler marked for cutting only if it stands alone between silences ("...um..."). Cutting a
    filler inside fluent speech makes an audible jump cut, so those are left in (as a human editor would)."""
    db = to_db(rms)
    floor = noise_floor_db(db)

    def voiced(t0, t1):
        a, b = max(0, int(t0 / HOP)), max(0, int(t1 / HOP))
        seg = db[a:b]
        return float((seg > floor + 10).mean()) if len(seg) else 0.0
    import re
    HARD = {"um", "umm", "uh", "uhm", "erm", "er", "hmm", "mm", "ah", "aaa", "ehh", "am", "aam"}
    total = kept = 0
    for u in units:
        keep = []
        for i in u["filler_idx"]:
            w = words[i]
            total += 1
            pure = re.sub(r"[^a-z]", "", w["w"].lower()) in HARD or not re.search(r"[a-z]", w["w"].lower())
            # pure fillers (um/uh) are always cut, at the quietest point beside them; words that are also
            # real words ("like", "matlab", "toh") only when they stand alone between silences
            if pure or (voiced(w["start"] - 0.22, w["start"] - 0.03) < quiet_frac and voiced(w["end"] + 0.03, w["end"] + 0.22) < quiet_frac):
                keep.append(i)
        kept += len(keep)
        u["filler_idx"] = keep
        u["fillers"] = len(keep)
    return total, kept
