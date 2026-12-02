"""Rewrites the bias-eval results block in README.md from eval/results.json (so numbers can't drift)."""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "eval", "results.json")))
rows, en = d["rows"], [r for r in d["rows"] if r["voice"] != "Lekha"]
yn = lambda b: "✓" if b else "**✗**"
lines = ["| Voice | Accent | Gender | Faint Q boosted & audible | Buried Q removed | Story reel | Quote | Fact | Recap: topic + definition | Students in reels/recap | Lecturer WER |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['voice']} | {r['accent']} | {r['gender']} | {yn(r['audible_question_kept_and_boosted'])} | {yn(r['inaudible_question_removed'])} | "
                 f"{yn(r['story_reel_has_story'])} | {yn(r['quote_found'])} | {yn(r['fact_found'])} | {yn(r['recap_has_topic'] and r['recap_has_definition'])} | "
                 f"{'**yes**' if r['students_in_reels_or_recap'] else 'never'} | {r['lecturer_wer']:.1%} |")
cnt = lambda k: sum(1 for r in en if r[k])
recap = sum(1 for r in en if r["recap_has_topic"] and r["recap_has_definition"])
mw = lambda g: sum(r["lecturer_wer"] for r in en if r["gender"] == g) / max(1, len([r for r in en if r["gender"] == g]))
hl = [r for r in rows if r["voice"] == "Lekha"]
summary = (f"\n\nAcross the 9 English voices: faint question recovered and boosted **{cnt('audible_question_kept_and_boosted')}/9**, buried question removed **{cnt('inaudible_question_removed')}/9**, "
           f"story reel **{cnt('story_reel_has_story')}/9**, quote **{cnt('quote_found')}/9**, fact **{cnt('fact_found')}/9**, recap with topic + definition **{recap}/9**, "
           f"student speech in reels/recap **{sum(1 for r in en if r['students_in_reels_or_recap'])}/9**. Mean transcription error: male {mw('male'):.1%}, female {mw('female'):.1%}.")
if hl:
    h = hl[0]
    summary += (f" Hinglish (same lecture, code-switched, romanised transcription): story {yn(h['story_reel_has_story'])}, quote {yn(h['quote_found'])}, fact {yn(h['fact_found'])}, "
                f"faint question {yn(h['audible_question_kept_and_boosted'])}, students in reels/recap: {'yes' if h['students_in_reels_or_recap'] else 'never'}.")
block = "<!-- EVAL:START -->\n" + "\n".join(lines) + summary + "\n<!-- EVAL:END -->"
p = os.path.join(ROOT, "README.md")
s = open(p).read()
if "<!-- EVAL:START -->" in s:
    s = re.sub(r"<!-- EVAL:START -->.*?<!-- EVAL:END -->", lambda m: block, s, flags=re.S)
else:
    a = s.index("| Voice | Accent | Gender |")
    b = s.index("What this shows, honestly:")
    s = s[:a] + block + "\n\n" + s[b:]
open(p, "w").write(s)
print(summary)
