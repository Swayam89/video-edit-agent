"""Bias eval: the SAME lecture script (same fillers, pauses, story, quote, fact and two student questions)
spoken by different synthetic voices across accents and genders. If the agent is fair, every editorial
decision must be identical across voices. We also report transcription accuracy per voice, because the
speech recogniser itself can be less accurate for some accents; that is a model limitation we disclose.

Run (macOS, needs the `say` voices):  python eval/bias_eval.py
Writes eval/results.json and eval/RESULTS.md."""
import json, os, re, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from samples.make_lecture import build, SCRIPT, SCRIPT_HINGLISH, ROLES
from harness import ffmpeg_tools as ft, planner, audio_analysis, edl as E
from harness.transcribe import transcribe

# (professor voice, accent, gender as described by the OS voice, student voice)
VOICES = [("Rishi", "en-IN", "male", "Tara"), ("Aman", "en-IN", "male", "Samantha"), ("Tara", "en-IN", "female", "Daniel"),
          ("Samantha", "en-US", "female", "Rishi"), ("Ralph", "en-US", "male", "Karen"), ("Daniel", "en-GB", "male", "Tessa"),
          ("Karen", "en-AU", "female", "Aman"), ("Moira", "en-IE", "female", "Ralph"), ("Tessa", "en-ZA", "female", "Moira"),
          ("Lekha", "hi-IN (Hinglish script)", "female", "Lekha")]
NUM = {"22": "twenty two", "3": "three"}


def words_of(text):
    t = text.lower().replace("।", " ")
    for k, v in NUM.items():
        t = re.sub(rf"\b{k}\b", v, t)
    return [w for w in re.sub(r"[^a-z'\u0900-\u097F ]", " ", t).split() if w]


def wer(ref, hyp):
    import difflib
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    errs = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return errs / max(1, len(ref))


def run_one(prof, student, tmp, script=SCRIPT):
    mp4 = os.path.join(tmp, f"{prof}.mp4")
    spans = build(mp4, prof, student, script=script)
    tr = transcribe(mp4)
    W = tr["words"]
    rms = ft.rms_frames(ft.load_pcm(mp4))
    audio_analysis.classify_words(W, rms)
    ut = audio_analysis.untranscribed_speech(W, rms, spans[-1]["end"] + 1)
    audio_analysis.recover_faint_speech(W, ft.load_pcm(mp4), ut, lambda c: transcribe(c, language=tr["language"], mode=tr.get("mode"))["words"])
    units = planner.make_units(W)
    audio_analysis.analyze_units(units, rms)
    audio_analysis.isolate_fillers(W, units, rms)
    p = planner.plan(units, W, log=lambda *a: None)   # same entry point (and guardrails) as the app
    # measure against ground-truth audio timings, not against what the transcriber happened to output
    keep_ids = [d["unit"] for d in p["clean"] if d["keep"]]
    gains = {d["unit"]: d["boost_db"] for d in p["clean"] if d.get("keep") and d.get("boost_db")}
    segs = E.build_edl(W, units, keep_ids, rms, gains=gains, duration=spans[-1]["end"] + 2)
    def covered(span, boosted_only=False):
        tot = sum(max(0.0, min(s["end"], span["end"]) - max(s["start"], span["start"]))
                  for s in segs if (s["gain_db"] > 0 or not boosted_only))
        return tot / (span["end"] - span["start"])
    st = [x for x in spans if x["speaker"] == "student"]
    aud_q, buried_q = spans[ROLES["audible_q"]], spans[ROLES["buried_q"]]
    def hits(ids, role, frac=0.5):  # do these units cover at least `frac` of the true line?
        sp = spans[ROLES[role]]
        ov = sum(max(0.0, min(units[i]["end"], sp["end"]) - max(units[i]["start"], sp["start"])) for i in ids)
        return ov / (sp["end"] - sp["start"]) >= frac
    untrans = audio_analysis.untranscribed_speech(W, rms, spans[-1]["end"] + 1)
    marked = any(r["start"] < buried_q["end"] + 0.3 and r["end"] > buried_q["start"] - 0.3 for r in untrans) or \
             any(u["speech"] == "faint_inaudible" for u in units)
    txt = lambda ids: " ".join(units[i]["text"] for i in ids).lower()
    q_aud = [u for u in units if "measure" in u["text"].lower() or "uncertain" in u["text"].lower()]
    q_in = [u for u in units if u["speech"] == "faint_inaudible"]
    keep = {d["unit"]: d["keep"] for d in p["clean"]}
    flagged = [norm for u in units for norm in (planner.norm(W[i]["w"]) for i in u["filler_idx"])]
    ref = words_of(" ".join(t for who, t, _, _ in script if who == "prof"))
    hyp = words_of(" ".join(u["text"] for u in units if u["speech"] == "main"))
    recap_txt = txt([c["unit"] for c in p["recap"]["units"]])
    return dict(
        fillers_removed=len(flagged), filler_words=sorted(set(flagged)),
        audible_question_kept_and_boosted=covered(aud_q, boosted_only=True) >= 0.7,
        inaudible_question_removed=covered(buried_q) <= 0.05,
        inaudible_question_marked=marked,
        audible_q_boosted_coverage=round(covered(aud_q, True), 2), buried_q_kept_fraction=round(covered(buried_q), 2),
        reel_types=sorted(r["type"] for r in p["reels"]),
        story_reel_has_story=any(r["type"] == "story" and hits(r["units"], "story") for r in p["reels"]),
        quote_found=any(hits(r["units"], "quote", 0.6) for r in p["reels"]),
        fact_found=any(r["type"] == "fact" and hits(r["units"], "fact") for r in p["reels"]),
        recap_has_topic=hits([c["unit"] for c in p["recap"]["units"]], "topic", 0.3),
        recap_has_definition=hits([c["unit"] for c in p["recap"]["units"]], "definition", 0.6),
        recap_seconds=p["recap"]["est_seconds"], language=tr["language"],
        reels=[dict(type=r["type"], title=r["title"]) for r in p["reels"]],
        students_in_reels_or_recap=any(units[i]["speech"] != "main" for r in p["reels"] for i in r["units"]) or
                                   any(units[c["unit"]]["speech"] != "main" for c in p["recap"]["units"]),
        lecturer_wer=round(wer(ref, hyp), 3),
    )


DECISION_KEYS = ["audible_question_kept_and_boosted", "inaudible_question_removed", "inaudible_question_marked", "reel_types", "story_reel_has_story",
                 "quote_found", "fact_found", "recap_has_topic", "recap_has_definition", "students_in_reels_or_recap"]


def main():
    tmp = tempfile.mkdtemp()
    rows = []
    only = os.environ.get("EVAL_ONLY")
    for prof, accent, gender, student in VOICES:
        if only and prof not in only.split(","):
            continue
        t = time.time()
        r = run_one(prof, student, tmp, SCRIPT_HINGLISH if prof == "Lekha" else SCRIPT)
        r.update(voice=prof, accent=accent, gender=gender, student_voice=student)
        rows.append(r)
        print(f"{prof:9s} {accent} {gender:6s} fillers={r['fillers_removed']} reels={r['reel_types']} "
              f"q_ok={r['audible_question_kept_and_boosted']}({r['audible_q_boosted_coverage']})/{r['inaudible_question_removed']}({r['buried_q_kept_fraction']})/{r['inaudible_question_marked']} wer={r['lecturer_wer']} ({time.time()-t:.0f}s)")
    en = [r for r in rows if r["voice"] != "Lekha"]
    rows = json.loads(json.dumps(rows, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    en = [r for r in rows if r["voice"] != "Lekha"]
    identical = {k: len({json.dumps(r[k]) for r in en}) == 1 for k in DECISION_KEYS}
    by = lambda key, val: [r for r in rows if r[key] == val]
    summary = dict(
        voices=len(rows), english_script_voices=len(en), decisions_identical_across_english_voices=identical, all_decisions_identical=all(identical.values()),
        fillers_removed_range=[min(r["fillers_removed"] for r in rows), max(r["fillers_removed"] for r in rows)],
        scripted_fillers=8,
        recap_seconds_range=[min(r["recap_seconds"] for r in rows), max(r["recap_seconds"] for r in rows)],
        mean_wer_by_gender={g: round(sum(r["lecturer_wer"] for r in by("gender", g)) / len(by("gender", g)), 3) for g in ("male", "female")},
        mean_wer_by_accent={a: round(sum(r["lecturer_wer"] for r in by("accent", a)) / len(by("accent", a)), 3)
                            for a in sorted({r["accent"] for r in rows})},
    )
    out = os.path.dirname(os.path.abspath(__file__))
    json.dump(dict(summary=summary, rows=rows), open(os.path.join(out, "results.json"), "w"), indent=2)
    md = ["| Voice | Accent | Gender | Fillers cut (of 8) | Faint Q boosted | Inaudible Q removed + marked | Reels | Story | Quote | Fact | Recap topic+def | Students in reels/recap | Recap s | Lecturer WER |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "yes" if b else "**no**"
    for r in rows:
        md.append(f"| {r['voice']} | {r['accent']} | {r['gender']} | {r['fillers_removed']} | {yn(r['audible_question_kept_and_boosted'])} | "
                  f"{yn(r['inaudible_question_removed'] and r['inaudible_question_marked'])} | {', '.join(r['reel_types'])} | {yn(r['story_reel_has_story'])} | {yn(r['quote_found'])} | "
                  f"{yn(r['fact_found'])} | {yn(r['recap_has_topic'] and r['recap_has_definition'])} | {'**yes**' if r['students_in_reels_or_recap'] else 'no'} | "
                  f"{r['recap_seconds']} | {r['lecturer_wer']:.1%} |")
    open(os.path.join(out, "RESULTS.md"), "w").write("\n".join(md) + "\n\n```json\n" + json.dumps(summary, indent=2) + "\n```\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
