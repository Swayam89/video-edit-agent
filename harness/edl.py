"""Turns unit decisions into exact cut points (source time). Cuts always land in the gap between
words, at the quietest 10 ms frame, so nobody is cut off mid-word. Fillers inside kept sentences
are cut out word by word; pauses longer than `max_pause` are shortened."""
from .ffmpeg_tools import snap_to_silence

PAD_IN, PAD_OUT = 0.08, 0.12


def build_edl(words, units, keep_units, rms, max_pause=0.45, drop_fillers=True, duration=None, gains=None):
    """keep_units: iterable of unit ids (any order; output is always chronological).
    gains: {unit_id: dB} for faint speech that must be boosted."""
    gains = gains or {}
    w2u = {}
    for u in units:
        for i in u["word_idx"]:
            w2u[i] = u["id"]
    keep_units = set(keep_units)
    kept = []
    for u in units:
        if u["id"] in keep_units:
            fill = set(u["filler_idx"]) if drop_fillers else set()
            kept += [i for i in u["word_idx"] if i not in fill]
    kept.sort()
    runs, cur = [], []
    for i in kept:
        if cur and (i != cur[-1] + 1 or words[i]["start"] - words[cur[-1]]["end"] > max_pause
                    or gains.get(w2u[i], 0) != gains.get(w2u[cur[-1]], 0)):
            runs.append(cur); cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    dur = duration or (words[-1]["end"] + 0.5 if words else 0)
    segs = []
    for r in runs:
        a, b = r[0], r[-1]
        prev_end = words[a - 1]["end"] if a > 0 else 0.0
        next_start = words[b + 1]["start"] if b + 1 < len(words) else dur
        lo = max(prev_end, words[a]["start"] - 0.3)
        s = snap_to_silence(rms, words[a]["start"] - PAD_IN, lo, words[a]["start"])
        hi = min(next_start, words[b]["end"] + 0.35)
        e = snap_to_silence(rms, words[b]["end"] + PAD_OUT, words[b]["end"], max(words[b]["end"], hi))
        segs.append(dict(start=round(max(0.0, s), 3), end=round(min(dur, e), 3), words=list(r),
                         gain_db=gains.get(w2u[a], 0.0), unit=w2u[a]))
    merged = []
    for s in segs:
        if merged and s["start"] - merged[-1]["end"] < 0.05 and s["gain_db"] == merged[-1]["gain_db"]:
            merged[-1]["end"] = s["end"]; merged[-1]["words"] += s["words"]
        else:
            merged.append(s)
    return [s for s in merged if s["end"] - s["start"] > 0.05]


def midword_violations(segments, words, tol=0.02):
    bad = []
    for k, s in enumerate(segments):
        for edge in ("start", "end"):
            t = s[edge]
            for i, w in enumerate(words):
                if w["start"] + tol < t < w["end"] - tol:
                    bad.append(dict(segment=k, edge=edge, t=t, word=w["w"], word_idx=i))
    return bad


def fix_midword(segments, words, violations):
    """A clipped word that belongs to this segment is included whole; a clipped word that the plan
    did NOT keep (e.g. the tail of a student's question) is excluded whole."""
    for v in violations:
        w, s = words[v["word_idx"]], segments[v["segment"]]
        mine = v["word_idx"] in s["words"]
        if v["edge"] == "start":
            s["start"] = round(max(0.0, w["start"] - 0.03), 3) if mine else round(w["end"] + 0.01, 3)
        else:
            s["end"] = round(w["end"] + 0.03, 3) if mine else round(w["start"] - 0.01, 3)
    return segments


def output_words(segments, words, units=None, low_conf=0.5):
    """Map kept words into output time (for captions). Faint-speaker words are tagged."""
    spk = {}
    for u in units or []:
        for i in u["word_idx"]:
            spk[i] = "student" if u.get("speech", "main") != "main" else "lecturer"
    out, off = [], 0.0
    for s in segments:
        for i in s["words"]:
            w = words[i]
            st = off + max(0.0, w["start"] - s["start"])
            en = off + min(s["end"], w["end"]) - s["start"]
            out.append(dict(w=w["w"], start=round(st, 3), end=round(max(st + 0.05, en), 3),
                            low=w.get("p", 1) < low_conf, spk=spk.get(i, "lecturer"), src=i))
        off += s["end"] - s["start"]
    return out


def source_to_output(segments, t):
    """Output time at which source time t (or the next kept moment after it) appears."""
    off = 0.0
    for s in segments:
        if t <= s["end"]:
            return round(off + max(0.0, t - s["start"]), 3)
        off += s["end"] - s["start"]
    return round(off, 3)


def total_duration(segments):
    return round(sum(s["end"] - s["start"] for s in segments), 3)
