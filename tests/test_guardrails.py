"""Fast unit tests for the planner's guardrails (no audio, no models). Run: python -m pytest tests -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import planner as P, edl as E


def W(text, t0=0.0, gap=0.05, dur=0.3, pause_after=None):
    out, t = [], t0
    for k, w in enumerate(text.split()):
        out.append(dict(w=w, start=round(t, 3), end=round(t + dur, 3), p=0.9))
        t += dur + (pause_after.get(k, gap) if pause_after else gap)
    return out


def test_like_as_filler_vs_verb():
    w = W("so, like, the lesson is simple")
    assert P.is_filler(w, 1)
    w = W("it looks like a tree")
    assert not P.is_filler(w, 2)
    w = W("I like this idea")
    assert not P.is_filler(w, 1)
    w = W("um okay")
    assert P.is_filler(w, 0)


def test_unique_line_cannot_be_dropped():
    words = W("Opportunity cost is the value of the next best thing. Every decision has a hidden price.")
    units = P.make_units(words)
    for u in units:
        u["speech"] = "main"
    bad = [dict(unit=0, keep=False, reason="boring"), dict(unit=1, keep=True, reason="ok")]
    assert any("unique line" in e for e in P.validate_clean(bad, units))


def test_reels_and_recap_never_include_students():
    words = W("Here is an interesting fact about markets and prices today. Sir what about risk in markets?")
    units = P.make_units(words)
    units[0]["speech"], units[1]["speech"] = "main", "faint_recoverable"
    assert P.validate_reels([dict(units=[0, 1], type="fact", title="x")], units, words)
    assert P.validate_recap(dict(units=[dict(unit=1, reason="x")]), units, words)


def test_recap_must_keep_order():
    words = W("First point is this one here. Second point is that one there.")
    units = P.make_units(words)
    for u in units:
        u["speech"] = "main"
    assert any("order" in e for e in P.validate_recap(dict(units=[dict(unit=1), dict(unit=0)]), units, words))


def test_midword_fix_excludes_words_not_in_plan():
    words = W("question here answer starts now")
    seg = [dict(start=words[1]["start"] + 0.1, end=words[4]["end"] + 0.05, words=[2, 3, 4], gain_db=0, unit=0)]
    v = E.midword_violations(seg, words)
    assert v and v[0]["word"] == "here"
    E.fix_midword(seg, words, v)
    assert seg[0]["start"] >= words[1]["end"]          # the unkept word is excluded, not pulled in
    assert not E.midword_violations(seg, words)


def test_selection_ignores_asr_confidence():
    a = W("the market moved because rates rose sharply this year")
    b = [dict(x, p=0.2) for x in a]                      # same words, low ASR confidence (e.g. accent)
    ua, ub = P.make_units(a), P.make_units(b)
    for u in ua + ub:
        u["speech"] = "main"
    assert P.heuristic_plan(ua, a)["clean"] == P.heuristic_plan(ub, b)["clean"]


def test_privacy_guardrail_applies_to_every_plan():
    words = W("Remember this. Sir is this on the exam today please? The key point is supply.")
    units = P.make_units(words)
    for u in units:
        u["speech"] = "main"
    units[1]["speech"] = "faint_recoverable"
    plan = dict(reels=[dict(units=[0, 1], type="quote", title="t")], recap=dict(units=[dict(unit=1), dict(unit=2)]))
    P.enforce_privacy(plan, units, log=lambda *a: None)
    assert plan["reels"] == [] and [c["unit"] for c in plan["recap"]["units"]] == [2]
