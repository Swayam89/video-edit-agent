"""Turns unit decisions into exact cut points (source time). Cuts always land in the gap between
words, at the quietest 10 ms frame, so nobody is cut off mid-word. Fillers inside kept sentences
are cut out word by word; pauses longer than `max_pause` are shortened."""
from .ffmpeg_tools import snap_to_silence

PAD_IN, PAD_OUT = 0.08, 0.12


HOP = 0.01


def _db(rms):
    import numpy as np
    return 20 * np.log10(np.maximum(rms, 1e-6))


def _to_silence(db, floor, t, direction, limit=0.5, margin=8.0):
    """Move t outward (direction -1 = earlier, +1 = later) to the first quiet frame, at most `limit` s.
    If there's no silence nearby we keep the extra audio rather than clip speech."""
    i = int(t / HOP)
    for k in range(int(limit / HOP)):
        j = i + direction * k
        if j < 0 or j >= len(db):
            break
        if db[j] < floor + margin:
            return round(max(0.0, j * HOP + (HOP if direction > 0 else 0.0)), 3)
    return round(max(0.0, t + direction * limit), 3)


def _quiet_edge(db, floor, t, direction, limit, margin=10.0, run=3):
    """First run of `run` quiet 10 ms frames from t in `direction` within `limit` s, else None."""
    i, n = int(t / HOP), 0
    for k in range(int(limit / HOP)):
        j = i + direction * k
        if j < 0 or j >= len(db):
            return None
        n = n + 1 if db[j] < floor + margin else 0
        if n >= run:
            j0 = j - direction * (run - 1)   # start of the quiet run, nearest the filler
            return round(max(0.0, j0 * HOP + (HOP if direction > 0 else 0.0)), 3)
    return None


def _best_blob(db, floor, t0, t1, margin=10.0, max_len=0.8, min_len=0.08):
    """Sound bursts (voiced runs separated by >= 50 ms of quiet) in a window around [t0, t1]; return the one
    overlapping [t0, t1] most, as (start, end) seconds, or None if it is too long to be a lone filler."""
    a, b = max(0, int((t0 - 0.3) / HOP)), min(len(db), int((t1 + 0.6) / HOP))
    voiced = db[a:b] > floor + margin
    blobs, start, quiet = [], None, 0
    for k, v in enumerate(voiced):
        if v:
            if start is None:
                start = k
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= 5:
                blobs.append((start, k - quiet + 1)); start, quiet = None, 0
    if start is not None:
        blobs.append((start, len(voiced)))
    best, score = None, 0.0
    for s, e in blobs:
        bs, be = (a + s) * HOP, (a + e) * HOP
        ov = max(0.0, min(be, t1) - max(bs, t0))
        if ov > score:
            best, score = (round(bs, 3), round(be, 3)), ov
    if best is None or not (min_len <= best[1] - best[0] <= max_len):
        return None
    return best


def _voiced_frac(db, floor, t0, t1, margin=10.0):
    a, b = max(0, int(t0 / HOP)), max(0, int(t1 / HOP))
    seg = db[a:b]
    return float((seg > floor + margin).mean()) if len(seg) else 0.0


def build_edl(words, units, keep_units, rms, max_pause=1.0, drop_fillers=True, duration=None, gains=None,
              keep_pause=0.4):
    """Subtractive, editor-style cut list (source time). Keeps each kept sentence's FULL audio span (including
    words the transcriber missed), leaves natural pauses under `max_pause` untouched, shortens only truly silent
    gaps to `keep_pause`, snaps every cut outward to real silence, and removes a filler only when the
    planner marked it as standing alone between silences. keep_units: unit ids; gains: {unit_id: dB}."""
    import numpy as np
    gains = gains or {}
    keep = set(keep_units)
    db = _db(rms)
    floor = float(np.percentile(db, 10))
    loud = db[db > floor + 10]
    speech_ref = float(np.percentile(loud, 60)) if len(loud) else floor + 30
    dur = duration or (words[-1]["end"] + 0.5 if words else 0)
    order = sorted(units, key=lambda u: u["start"])
    pos = {u["id"]: k for k, u in enumerate(order)}
    spans = []
    for u in order:
        if u["id"] not in keep:
            continue
        k = pos[u["id"]]
        lo = order[k - 1]["end"] if k > 0 and order[k - 1]["id"] not in keep else 0.0
        hi = order[k + 1]["start"] if k + 1 < len(order) and order[k + 1]["id"] not in keep else dur
        s = max(lo, _to_silence(db, floor, u["start"], -1))
        e = min(hi, _to_silence(db, floor, u["end"], +1))
        spans.append(dict(start=s, end=max(e, s + 0.05), units=[u["id"]], gain_db=gains.get(u["id"], 0.0), k=k))
    segs = []
    for sp in spans:
        if segs:
            prev = segs[-1]
            between = [order[j]["id"] for j in range(prev["k"] + 1, sp["k"])]
            gap = sp["start"] - prev["end"]
            contiguous = not between
            # a long gap that still contains lecturer-level sound is speech the transcriber missed: keep it.
            # (quiet audience speech is below this level, so an inaudible question is still cut)
            speechy = contiguous and gap > max_pause and _voiced_frac(db, floor, prev["end"], sp["start"],
                                                                      margin=speech_ref - 12 - floor) > 0.25
            if contiguous and (gap <= max_pause or speechy):
                if sp["gain_db"] == prev["gain_db"]:
                    prev["end"] = sp["end"]; prev["units"] += sp["units"]; prev["k"] = sp["k"]
                    continue
                mid = round(prev["end"] + max(0.0, gap) / 2, 3)   # different gain: split, remove nothing
                prev["end"] = mid
                sp = dict(sp, start=mid)
            else:  # a real cut: keep a natural breath either side of it
                pad = keep_pause / 2
                prev["end"] = round(min(prev["end"] + pad, prev["end"] + max(0.0, gap) / 2), 3)
                sp = dict(sp, start=round(max(sp["start"] - pad, sp["start"] - max(0.0, gap) / 2), 3))
        segs.append(dict(sp))
    # don't chop the lecturer at the very start/end just because the transcript starts late / stops early
    m = speech_ref - 12 - floor
    if segs and segs[-1]["k"] == len(order) - 1 and _voiced_frac(db, floor, segs[-1]["end"], dur, margin=m) > 0.25:
        segs[-1]["end"] = dur
    if segs and spans and spans[0]["k"] == 0 and _voiced_frac(db, floor, 0.0, segs[0]["start"], margin=m) > 0.25:
        segs[0]["start"] = 0.0
    # remove isolated fillers (the planner only marks fillers that stand alone between silences)
    if drop_fillers:
        fill = sorted(i for u in units if u["id"] in keep for i in u["filler_idx"])
        for i in fill:
            w = words[i]
            prev_end = words[i - 1]["end"] if i > 0 else 0.0
            next_start = words[i + 1]["start"] if i + 1 < len(words) else dur
            for n, s in enumerate(segs):
                if s["start"] - 0.3 <= w["start"] and w["end"] <= s["end"] + 0.3:
                    # cut at the quietest 10 ms just before and just after the filler (never into a neighbour word)
                    # the transcriber's filler timestamps are loose: follow the audio outward to the real
                    # silence on each side, but never past the neighbouring words
                    # Find the filler's actual sound: the separate burst of sound (bounded by real silence)
                    # that best overlaps where the transcriber says the filler is. Its timestamps can be
                    # off by half a second, so we trust the waveform for the edges, and skip the cut if
                    # the filler runs into a neighbouring word with no silence between them.
                    blob = _best_blob(db, floor, w["start"], w["end"])
                    if blob is None:
                        break
                    ov = lambda x0, x1: max(0.0, min(blob[1], x1) - max(blob[0], x0))
                    own = ov(w["start"], w["end"])
                    neigh = max([ov(words[j]["start"], words[j]["end"]) for j in (i - 1, i + 1) if 0 <= j < len(words)] or [0.0])
                    if neigh > own:   # that sound is mostly a real neighbouring word: don't touch it
                        break
                    a, b = blob[0] - 0.02, blob[1] + 0.03
                    if b <= a:
                        break
                    if a - s["start"] <= 0.1:          # filler opens the segment: start after it
                        s["start"] = max(s["start"], b)
                    elif s["end"] - b <= 0.1:          # filler closes the segment: end before it
                        s["end"] = min(s["end"], a)
                    else:
                        segs[n:n + 1] = [dict(s, end=a), dict(s, start=b)]
                    break
    removed = {i for u in units if u["id"] in keep for i in u["filler_idx"]} if drop_fillers else set()
    out = []
    for s in segs:
        ws = [i for i, w in enumerate(words) if s["start"] <= (w["start"] + w["end"]) / 2 < s["end"]
              and i not in removed and _unit_of(units, i) in keep]
        out.append(dict(start=round(s["start"], 3), end=round(min(dur, s["end"]), 3), words=ws,
                        gain_db=s["gain_db"], unit=s["units"][0]))
    return [s for s in out if s["end"] - s["start"] > 0.05]


_U = {}


def _unit_of(units, i):
    key = id(units)
    if key not in _U:
        _U.clear()
        _U[key] = {j: u["id"] for u in units for j in u["word_idx"]}
    return _U[key].get(i)


def build_edl_wordruns(words, units, keep_units, rms, max_pause=0.45, drop_fillers=True, duration=None, gains=None):
    """Previous word-run editor (kept for reference/tests): cut list from transcribed words only.
    Too aggressive on far-field audio where the transcriber misses or mistimes words."""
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
