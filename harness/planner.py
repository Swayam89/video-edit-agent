"""Planner: reads the lecture transcript and decides three things, each with a written reason:
  1. clean  - keep/drop per sentence unit (drop retakes / filler-only lines; faint questions are decided
              by acoustics, not by the model)
  2. reels  - the professor's stories, surprising facts and quotable lines, as 8-60 s clips
  3. recap  - the key sentences for a <=60 s "lecture in a minute" Short, in original order

Two interchangeable brains share one JSON contract:
  * Claude (Anthropic API) when ANTHROPIC_API_KEY is set,
  * a deterministic heuristic planner otherwise, and as a per-part fallback when the LLM output
    fails validation.
Exact cut points are computed later by code from word timestamps + audio energy, so the model can
never cut mid-word, reorder speech, or write words into anyone's mouth.

Fairness by construction: nothing here uses ASR confidence, pitch, voice, name or any speaker trait.
"""
import difflib, json, os, re

FILLERS = {"um", "uh", "erm", "er", "uhm", "hmm", "mm", "ah", "umm", "aaa", "ehh", "हम्म", "अं", "आ"}
# Hindi/Hinglish discourse fillers: real words too ("matlab" = "meaning"), so like "like" they are
# only cut when set off by commas or pauses.
SOFT_FILLERS = {"like", "am", "aam", "amm", "matlab", "toh", "to", "yaani", "achha", "accha", "haan", "na",
                "मतलब", "तो", "यानी", "अच्छा", "हाँ", "ना"}
LIKE_NOT_FILLER_BEFORE = {"looks", "look", "looked", "looking", "seems", "seem", "seemed", "feel", "feels", "felt",
                          "sounds", "sound", "would", "i", "we", "they", "you", "don't", "didn't", "much", "just",
                          "things", "something", "anything", "nothing", "more", "less", "exactly", "really"}
PAUSE_BREAK = 0.7
RECAP_BUDGET = 55.0

CUES = {  # English + Hinglish (romanised) + Hindi (Devanagari)
    "story": ["let me tell you", "when i was", "i remember", "years ago", "true story", "back when", "my first job",
              "once i", "a student of mine", "i once",
              "jab main", "ek baar", "ek kahani", "kahani sunata", "mere saath", "mujhe yaad hai",
              "for example", "for instance", "example ke liye", "maan lo", "suppose", "imagine", "real life",
              "mere ek", "meri company", "interview",
              "जब मैं", "एक बार", "कहानी", "मेरे साथ", "मुझे याद है"],
    "fact": ["interesting fact", "did you know", "studies show", "research shows", "fun fact", "it turns out",
             "surprisingly", "the data shows", "pata hai", "kya aap jaante", "interesting baat", "research kehti",
             "the reason is", "isliye", "is the biggest", "most companies", "in india",
             "क्या आप जानते", "पता है", "दिलचस्प बात", "रिसर्च"],
    "quote": ["the lesson is", "remember this", "never forget", "always remember", "my advice", "the most expensive",
              "the key is", "the secret is", "yaad rakhna", "yaad rakho", "seekh yeh", "याद रखना", "याद रखो", "सबसे महंगा",
              "most important", "sabse important", "dhyan rakhna", "never ever", "rule is", "golden rule"],
}
LOGISTICS = ["next class", "moving on", "read chapter", "on the exam", "homework", "attendance", "assignment",
             "deadline", "submit", "quiz on", "office hours", "agli class", "exam mein", "अगली क्लास", "exam में",
             "पढ़ के आना", "padh ke aana"]
DEFINITION = [" is the ", " means ", "is called", "we use", "defined as", " is when ", "refers to",
              "matlab hai", "ko kehte hain", "kehte hain", "का मतलब", "मतलब है", "कहते हैं", "यानी"]
TOPIC = ["today we", "talk about", "aaj hum", "baat karenge", "आज हम", "बात करेंगे", "के बारे में"]


def norm(w):
    # keep Devanagari vowel signs and viramas (Python's \w drops them)
    return re.sub(r"[^\w'\u0900-\u097F]", "", w.lower())


def is_filler(words, i):
    """'um/uh' are always fillers. 'like' and 'you know' only when set off by commas or pauses
    ("so, like, the lesson"), never in "it looks like a tree" or "I like this"."""
    w = words[i]
    n = norm(w["w"])
    if n in FILLERS:
        return True
    prev = words[i - 1] if i > 0 else None
    nxt = words[i + 1] if i + 1 < len(words) else None
    set_off = w["w"].rstrip().endswith(",") or (prev is not None and prev["w"].rstrip().endswith(","))
    pause = (prev is not None and w["start"] - prev["end"] > 0.25) or (nxt is not None and nxt["start"] - w["end"] > 0.25)
    if n in SOFT_FILLERS:
        if n == "like" and prev is not None and norm(prev["w"]) in LIKE_NOT_FILLER_BEFORE:
            return False
        if n in ("am", "aam", "amm") and prev is not None and norm(prev["w"]) in ("i", "i'm", "who", "what"):
            return False  # "I am" is a verb; "Am," set off by commas is the transcriber's spelling of "um"
        if n in ("to", "na"):  # too common as real words; only when fully isolated by pauses and commas
            return w["w"].rstrip().endswith(",") and set_off and pause
        return w["w"].rstrip().endswith(",") or (set_off and pause)
    if n == "know" and prev is not None and norm(prev["w"]) == "you" and w["w"].rstrip().endswith(","):
        return True
    if n == "you" and nxt is not None and norm(nxt["w"]) == "know" and nxt["w"].rstrip().endswith(","):
        return True
    return False


def make_units(words):
    units, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["start"] - cur[-1]["end"] > PAUSE_BREAK or w.get("cls", "main") != cur[-1].get("cls", "main")):
            units.append(cur); cur = []
        cur.append(dict(w, i=i))
        if w["w"].rstrip()[-1:] in ".?!।":  # । = Devanagari full stop
            units.append(cur); cur = []
    if cur:
        units.append(cur)
    out = []
    for k, u in enumerate(units):
        idx = [x["i"] for x in u]
        fill = [i for i in idx if is_filler(words, i)]
        content = [norm(words[i]["w"]) for i in idx if i not in fill and norm(words[i]["w"])]
        out.append(dict(id=k, start=u[0]["start"], end=u[-1]["end"], text=" ".join(x["w"] for x in u),
                        word_idx=idx, filler_idx=fill, content=content, fillers=len(fill)))
    return out


def clean_duration(u, words):
    """Approximate unit length after fillers and inner pauses are cut."""
    keep = [i for i in u["word_idx"] if i not in u["filler_idx"]]
    if not keep:
        return 0.0
    d = sum(words[i]["end"] - words[i]["start"] for i in keep)
    return round(d + 0.12 * len(keep), 2)


# ---------------- 1. clean ----------------
def _restarts(content):
    return sum(1 for a, b in zip(content, content[1:]) if a == b)


def take_score(u):
    return round(-2.0 * u["fillers"] - 1.5 * _restarts(u["content"]), 3)


def retake_groups(units, thresh=0.7, window=3):
    group = list(range(len(units)))
    for i, u in enumerate(units):
        if u.get("speech", "main") != "main" or len(u["content"]) < 4:
            continue
        for j in range(i + 1, min(len(units), i + 1 + window)):
            v = units[j]
            if v.get("speech", "main") != "main" or len(v["content"]) < 4:
                continue
            s = difflib.SequenceMatcher(None, u["content"], v["content"]).ratio()
            if s >= thresh:
                group[j] = group[i]
    groups = {}
    for i, g in enumerate(group):
        groups.setdefault(g, []).append(i)
    return list(groups.values())


def heuristic_clean(units):
    dec = {}
    for u in units:
        if u.get("speech") == "faint_inaudible":
            dec[u["id"]] = dict(unit=u["id"], keep=False, reason=(
                f"Faint speech {u['rel_db']} dB below the lecturer, only {u['snr_db']} dB above room noise: "
                f"not recoverable, removed and marked."))
        elif u.get("speech") == "faint_recoverable":
            dec[u["id"]] = dict(unit=u["id"], keep=True, boost_db=u["boost_db"], reason=(
                f"Faint question ({u['rel_db']} dB below lecturer) but {u['snr_db']} dB above room noise: "
                f"boosted +{u['boost_db']} dB and denoised so it can be heard."))
    for g in retake_groups(units):
        g = [i for i in g if i not in dec]
        if not g:
            continue
        if len(g) == 1:
            u = units[g[0]]
            if not u["content"]:
                dec[u["id"]] = dict(unit=u["id"], keep=False, reason="Only filler words, no content.")
            else:
                why = "Unique line" + (f"; {u['fillers']} filler word(s) cut inside it." if u["fillers"] else ".")
                dec[u["id"]] = dict(unit=u["id"], keep=True, reason=why)
            continue
        best = sorted(g, key=lambda i: (take_score(units[i]), i), reverse=True)[0]
        for i in g:
            dec[i] = dict(unit=i, keep=i == best, reason=(
                f"Best of {len(g)} takes of this line." if i == best else
                f"Repeated take of unit {best}; weaker (score {take_score(units[i])} vs {take_score(units[best])})."))
    return [dec[u["id"]] for u in units]


# ---------------- 2. reels ----------------
def _cue(text, kind):
    t = " " + text.lower() + " "
    return any(c in t for c in CUES[kind])


def _logistics(text):
    t = text.lower()
    return any(c in t for c in LOGISTICS)


def heuristic_reels(units, words, max_len=50.0):
    reels = []
    main = lambda u: u.get("speech", "main") == "main"
    used = {"story": set(), "fact": set(), "quote": set()}
    for u in units:
        if not main(u):
            continue
        for kind in ("story", "fact", "quote"):
            if not _cue(u["text"], kind) or u["id"] in used[kind]:
                continue
            ids = [u["id"]]
            if kind == "quote" and re.search(r"(lesson is|remember this|my advice|key is|secret is|yaad rakhna|याद रखना)[^.?!।]*[.?!:।]?\s*$",
                                             u["text"].lower()) and u["id"] + 1 < len(units) and main(units[u["id"] + 1]):
                ids.append(u["id"] + 1)  # cue sentence introduces the quote that follows (lecturer only)
            dur = sum(clean_duration(units[i], words) for i in ids)
            j = ids[-1] + 1
            while kind in ("story", "fact") and j < len(units):
                v = units[j]
                new_cue = (_cue(v["text"], "story") or _cue(v["text"], "fact")) and dur >= 6.0  # a lead-in may be followed by its story
                if not main(v) or _logistics(v["text"]) or new_cue or v["start"] - units[j - 1]["end"] > 3.0:
                    break
                d = clean_duration(v, words)
                if dur + d > max_len:
                    break
                ids.append(j); dur += d; j += 1
            if dur < 4.0:
                continue
            used[kind].update(ids)
            core = units[ids[1] if kind == "story" and len(ids) > 1 and len(units[ids[0]]["content"]) < 8 else ids[0]]
            if kind == "quote":
                core = units[ids[-1]]
            snippet = " ".join(core["text"].split()[:9]).rstrip(",.")
            label = {"story": "Story from class", "fact": "Interesting fact", "quote": "Quote of the lecture"}[kind]
            reels.append(dict(units=ids, type=kind, title=f"{label}: {snippet}...",
                              reason=f"Unit {u['id']} contains a {kind} cue; {len(ids)} sentence(s), ~{dur:.0f}s."))
    # no two shorts may show the same sentences: keep the first (story > fact > quote by order found),
    # drop any later one that shares more than half of its sentences with one already kept
    out = []
    for r in reels:
        s = set(r["units"])
        if any(len(s & set(o["units"])) > 0.5 * min(len(s), len(o["units"])) for o in out):
            continue
        out.append(r)
    return out[:6]


# ---------------- 3. recap ----------------
def unit_importance(u, reel_units, dur=0.0):
    t = " " + u["text"].lower() + " "
    s, why = 0.0, []
    if any(c in t for c in DEFINITION):
        s += 3; why.append("defines a concept")
    if any(c in t for c in TOPIC):
        s += 3; why.append("states the topic")
    if u["id"] in reel_units:
        s += 2.5; why.append("story/fact/quote")
    s += min(2.0, len(u["content"]) / 8)
    if _logistics(u["text"]):
        s -= 6; why.append("logistics")
    if len(u["content"]) < 4:
        s -= 5; why.append("too short")
    if ("let me tell you" in t or "story" in t or "कहानी" in t or "kahani" in t) and len(u["content"]) < 8:
        s -= 4; why.append("story lead-in without the story")
    if dur > 10:  # long anecdotes belong in their own reel; the recap prefers dense teaching lines
        s -= 0.3 * (dur - 10); why.append("long")
    return round(s, 2), why


def heuristic_recap(units, words, clean_dec, reels, budget=RECAP_BUDGET):
    keepable = {d["unit"] for d in clean_dec if d["keep"]}
    reel_units = {i for r in reels for i in r["units"]}
    cands = []
    for u in units:
        if u.get("speech", "main") != "main" or u["id"] not in keepable:
            continue
        s, why = unit_importance(u, reel_units, clean_duration(u, words))
        if s > 0:
            cands.append((s, u["id"], why))
    chosen, total = [], 0.0
    for s, i, why in sorted(cands, key=lambda x: (-x[0], x[1])):
        d = clean_duration(units[i], words)
        if total + d <= budget:
            chosen.append(dict(unit=i, reason=f"score {s}: " + (", ".join(why) or "content")))
            total += d
    chosen.sort(key=lambda c: c["unit"])
    return dict(units=chosen, est_seconds=round(total, 1))


def heuristic_plan(units, words, prefs=None):
    clean = heuristic_clean(units)
    _apply_overrides(clean, prefs)
    reels = heuristic_reels(units, words)
    recap = heuristic_recap(units, words, clean, reels)
    return dict(planner="heuristic-v2", clean=clean, reels=reels, recap=recap)


def _apply_overrides(clean, prefs):
    forced = {int(k): v for k, v in ((prefs or {}).get("forced") or {}).items()}
    for d in clean:
        if d["unit"] in forced:
            d["keep"] = bool(forced[d["unit"]])
            d["reason"] = f"Human override: {'keep' if d['keep'] else 'drop'}. (was: {d['reason']})"


# ---------------- LLM brain ----------------
LLM_SYSTEM = """You are the planning step of an agent that edits recorded university lectures for students.
You receive numbered transcript units with timestamps and an acoustic speech class
(main = lecturer, faint_* = quiet audience speech, already decided by acoustics; do not change those).
Return ONLY JSON with three parts:
{"clean":[{"unit":id,"keep":bool,"reason":str}],            // one per MAIN unit: drop only repeated takes / false starts / filler-only lines
 "reels":[{"units":[ids],"type":"story"|"fact"|"quote","title":str,"reason":str}],  // professor's personal stories, surprising facts, quotable lines; contiguous ids; 8-50 s each; at most 5
 "recap":{"units":[{"unit":id,"reason":str}]}}            // key teaching sentences for a <=55 s summary, ascending order
Rules: judge only the words. Never use or guess anyone's gender, accent, age, caste, religion, region or other
personal trait; transcription confidence is not a quality signal. Never include audience (faint_*) units in reels or
recap (student privacy). Never invent, paraphrase or reorder words; titles must only describe what was said.
If unsure, keep the unit and say you are unsure."""


def llm_plan(units, words, prefs=None, model=None):
    import anthropic
    model = model or os.environ.get("PLANNER_MODEL", "claude-sonnet-5-5")
    lines = "\n".join(f"[{u['id']}] {u['start']:.1f}-{u['end']:.1f}s ({clean_duration(u, words):.0f}s clean) "
                      f"{u.get('speech', 'main')}: {u['text']}" for u in units)
    memo = ""
    if prefs and prefs.get("notes"):
        memo = "\nEditor preferences remembered from earlier sessions:\n- " + "\n- ".join(prefs["notes"][-10:])
    msg = anthropic.Anthropic().messages.create(model=model, max_tokens=4000, system=LLM_SYSTEM,
                                                messages=[{"role": "user", "content": f"Units:\n{lines}{memo}"}])
    txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return model, json.loads(re.search(r"\{.*\}", txt, re.S).group(0))


# ---------------- guardrails ----------------
def validate_clean(clean, units):
    errs = []
    if sorted(d.get("unit") for d in clean) != list(range(len(units))):
        errs.append("clean plan must cover every unit exactly once")
    by = {d.get("unit"): d for d in clean}
    for g in retake_groups(units):
        mains = [i for i in g if units[i].get("speech", "main") == "main"]
        if len(mains) == 1 and units[mains[0]]["content"] and not by.get(mains[0], {}).get("keep", True) \
                and "Human override" not in by.get(mains[0], {}).get("reason", ""):
            errs.append(f"unit {mains[0]} is a unique line but was dropped")
        if len(mains) > 1 and not any(by.get(i, {}).get("keep") for i in mains):
            errs.append(f"every take of line {mains} was dropped")
    for d in clean:
        if not str(d.get("reason", "")).strip():
            errs.append(f"unit {d.get('unit')} has no reason")
    return errs


def validate_reels(reels, units, words):
    errs = []
    for r in reels:
        ids = r.get("units") or []
        if not ids or ids != list(range(ids[0], ids[0] + len(ids))):
            errs.append(f"reel {r.get('title')} is not a contiguous run of units"); continue
        if any(not (0 <= i < len(units)) or units[i].get("speech", "main") != "main" for i in ids):
            errs.append(f"reel {r.get('title')} includes audience speech (privacy) or bad ids")
        d = sum(clean_duration(units[i], words) for i in ids if 0 <= i < len(units))
        if d > 60:
            errs.append(f"reel {r.get('title')} is {d:.0f}s (> 60s)")
        if r.get("type") not in ("story", "fact", "quote"):
            errs.append(f"reel {r.get('title')} has unknown type")
    return errs


def validate_recap(recap, units, words):
    ids = [c.get("unit") for c in recap.get("units", [])]
    errs = []
    if ids != sorted(ids):
        errs.append("recap must keep original order")
    if any(not (0 <= i < len(units)) or units[i].get("speech", "main") != "main" for i in ids):
        errs.append("recap includes audience speech (privacy) or bad ids")
    elif sum(clean_duration(units[i], words) for i in ids) > 59:
        errs.append("recap longer than 59 s")
    if not ids:
        errs.append("recap is empty")
    return errs


def enforce_privacy(p, units, log=print):
    """Guardrail applied to EVERY plan, whichever brain made it: audience (student) speech never goes
    into a reel or the recap. Offending reels are dropped; offending recap sentences are taken out."""
    is_main = lambda i: 0 <= i < len(units) and units[i].get("speech", "main") == "main"
    bad = [r for r in p["reels"] if not all(is_main(i) for i in r["units"])]
    if bad:
        log("guardrail", f"Privacy: dropped {len(bad)} reel(s) that contained student speech")
        p["reels"] = [r for r in p["reels"] if r not in bad]
    before = len(p["recap"]["units"])
    p["recap"]["units"] = [c for c in p["recap"]["units"] if is_main(c["unit"])]
    if len(p["recap"]["units"]) != before:
        log("guardrail", f"Privacy: took {before - len(p['recap']['units'])} student sentence(s) out of the recap")
    return p


def plan(units, words, prefs=None, log=print):
    p = _plan(units, words, prefs, log)
    return enforce_privacy(p, units, log)


def _plan(units, words, prefs=None, log=print):
    base = heuristic_plan(units, words, prefs)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        log("planner", "No ANTHROPIC_API_KEY set: using the deterministic heuristic planner")
        return base
    try:
        model, data = llm_plan(units, words, prefs)
    except Exception as e:
        log("planner", f"LLM planner unavailable ({type(e).__name__}: {str(e)[:160]}); using heuristic planner")
        return base
    out = dict(planner=f"llm:{model}", clean=base["clean"], reels=base["reels"], recap=base["recap"], fallbacks=[])
    # acoustic decisions (faint units) always come from measurement, never from the model
    by = {d["unit"]: d for d in base["clean"]}
    llm_clean = {d.get("unit"): d for d in data.get("clean", []) if isinstance(d, dict)}
    merged = [by[u["id"]] if u.get("speech", "main") != "main" or u["id"] not in llm_clean
              else dict(unit=u["id"], keep=bool(llm_clean[u["id"]].get("keep", True)),
                        reason=str(llm_clean[u["id"]].get("reason", ""))) for u in units]
    _apply_overrides(merged, prefs)
    e = validate_clean(merged, units)
    if e:
        out["fallbacks"].append(dict(part="clean", errors=e)); log("guardrail", f"LLM clean plan rejected: {e}")
    else:
        out["clean"] = merged
    reels = data.get("reels", [])
    e = validate_reels(reels, units, words)
    if e or not reels:
        out["fallbacks"].append(dict(part="reels", errors=e or ["empty"])); log("guardrail", f"LLM reels rejected: {e or 'empty'}")
    else:
        out["reels"] = reels[:5]
    recap = data.get("recap", {})
    e = validate_recap(recap, units, words)
    if e:
        out["fallbacks"].append(dict(part="recap", errors=e)); log("guardrail", f"LLM recap rejected: {e}")
    else:
        recap["est_seconds"] = round(sum(clean_duration(units[c["unit"]], words) for c in recap["units"]), 1)
        out["recap"] = recap
    return out
