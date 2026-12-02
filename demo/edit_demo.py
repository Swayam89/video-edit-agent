"""Edits demo/raw.webm (screen recording of a real run) into demo/classcut_demo.mp4:
real-time where something is happening, sped up while the agent renders, with a text-to-speech
narration track (macOS `say`) and the real audio of the rendered outputs where they play."""
import json, os, subprocess

D = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(D, "marks.json")))
mk, run_dir, q_t = M["marks"], M["run_dir"], M["q_t"]
VOICE, RATE = os.environ.get("VOICE", "Samantha"), "182"

LINES = {
    "s1": "Every class at Masters Union is recorded, but nobody rewatches an hour of ums, dead air, and questions you "
          "can't hear. This is ClassCut, an agent that edits lecture recordings. I confirm the recording is covered by "
          "our consent policy and drop it in. The agent transcribes live, in English or Hindi, and measures the audio: "
          "the lecturer's level, the room noise, and how audible every sentence is.",
    "s2": "Here's its plan, with a reason for every change. Fillers are cut, long pauses trimmed. This student question "
          "is twenty decibels quieter, but still above the room noise, so the agent boosts it. A question buried in "
          "noise is removed and marked, never guessed. It also found the professor's story, a quote, and a fact for reels.",
    "s3": "Nothing renders until a named human approves. Then the agent renders each output and checks its own work: "
          "length, loudness, clipping, mid-word cuts, and caption sync, by re-listening to its own video. If a check "
          "fails, it fixes it and renders again. Every output passed. Let's listen.",
    "tail": "We tested fairness with the same lecture in nine accents, male and female, plus Hinglish. Decisions never "
            "use transcription confidence, which is lower for some accents. Built with faster-whisper and FFmpeg. "
            "Road to YC, MU.",
}


def sh(*a):
    subprocess.run(a, check=True, capture_output=True)


def dur(f):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                                capture_output=True, text=True).stdout)


nar = {}
for k, txt in LINES.items():
    a = os.path.join(D, f"n_{k}.aiff")
    sh("say", "-v", VOICE, "-r", RATE, "-o", a, txt)
    nar[k] = (a, dur(a))

raw = os.path.join(D, "raw.webm")
# source segments (seconds in raw), the narration they carry and a minimum on-screen length
segs = [
    ("s1", 0.0, mk["plan_ready"], "s1", None),
    ("s2", mk["plan_ready"], mk["approve"], "s2", None),
    ("s3", mk["approve"], mk["render_done"], "s3", 20.0),
    ("s4", mk["render_done"], mk["end"], None, None),
]
plan, t = [], 0.0
for name, a, b, line, natural in segs:
    src = b - a
    need = (nar[line][1] + 0.6) if line else src
    target = max(need, natural if natural else (src if not line else min(src, need)))
    if line is None:
        target = src
    plan.append(dict(name=name, a=a, b=b, speed=src / target, start=t, len=target, line=line))
    t += target
tail = nar["tail"][1] + 1.2
total = t + tail

fc, ins = [], ["-i", raw]
for i, p in enumerate(plan):
    fc.append(f"[0:v]trim=start={p['a']:.3f}:end={p['b']:.3f},setpts=(PTS-STARTPTS)/{p['speed']:.5f},fps=30,scale=1280:800[v{i}]")
fc.append("".join(f"[v{i}]" for i in range(len(plan))) + f"concat=n={len(plan)}:v=1:a=0,tpad=stop_mode=clone:stop_duration={tail:.2f}[vout]")

# audio: narration + the real audio of the outputs as they play in segment 4
alabels, idx = [], 1
for p in plan:
    if p["line"]:
        ins += ["-i", nar[p["line"]][0]]
        ms = int((p["start"] + 0.3) * 1000)
        fc.append(f"[{idx}:a]aresample=48000,adelay={ms}|{ms}[a{idx}]"); alabels.append(f"[a{idx}]"); idx += 1
s4 = plan[3]
clips = [("clean_lecture", "out_clean", q_t, 7.0), ("reel_1_story", "out_story", 3.0, 7.0), ("recap_60s", "out_recap", 0.5, 7.0)]
for name, key, off, secs in clips:
    f = os.path.join(run_dir, "out", f"{name}.mp4")
    if key in mk and os.path.exists(f):
        ins += ["-ss", f"{off:.2f}", "-t", f"{secs:.2f}", "-i", f]
        ms = int((s4["start"] + (mk[key] - s4["a"])) * 1000)
        fc.append(f"[{idx}:a]aresample=48000,afade=t=in:d=0.15,afade=t=out:st={secs - 0.3:.2f}:d=0.3,adelay={ms}|{ms}[a{idx}]")
        alabels.append(f"[a{idx}]"); idx += 1
ins += ["-i", nar["tail"][0]]
ms = int((t + 0.4) * 1000)
fc.append(f"[{idx}:a]aresample=48000,adelay={ms}|{ms}[a{idx}]"); alabels.append(f"[a{idx}]")
fc.append("".join(alabels) + f"amix=inputs={len(alabels)}:normalize=0:duration=longest,apad,atrim=0:{total:.2f},loudnorm=I=-16:TP=-1.5[aout]")

out = os.path.join(D, "classcut_demo.mp4")
cmd = ["ffmpeg", "-y", "-v", "error"] + ins + ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "[aout]",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
       "-movflags", "+faststart", "-t", f"{total:.2f}", out]
subprocess.run(cmd, check=True)
print(json.dumps(dict(total=round(total, 1), segments=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items()} for p in plan]), indent=1))
print(out, round(dur(out), 1), "s", round(os.path.getsize(out) / 1e6, 1), "MB")
