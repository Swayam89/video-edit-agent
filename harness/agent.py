"""The agent loop.

  analyze(run)  : probe -> transcribe -> acoustic analysis -> plan (LLM or heuristic) -> draft previews
                  then STOPS in state `awaiting_approval`. Nothing is exported before a human approves.
  produce(run)  : for every approved output: build EDL -> pre-render check (mid-word cuts) -> render ->
                  verify (duration, platform length, resolution, clipping, loudness, caption layout,
                  caption sync by re-listening to the output) -> apply fixes -> re-render, max MAX_ITERS.
                  Anything still failing is marked `needs_review`, never silently passed.
"""
import os, statistics, traceback
from . import ffmpeg_tools as ft, planner, audio_analysis, edl as E, captions as C, checks as K
from .memory import Run, sha256, load_prefs, save_prefs
from .transcribe import transcribe

MAX_ITERS = int(os.environ.get("MAX_ITERS", "3"))
MAX_SOURCE_MIN = float(os.environ.get("MAX_SOURCE_MIN", "120"))
VERIFY_MODEL = os.environ.get("VERIFY_MODEL", os.environ.get("WHISPER_MODEL", "small"))


def _ctx(run):
    words = run.load("transcript.json")["words"]
    units = run.load("units.json")
    return words, units


def analyze(run: Run, src):
    try:
        run.meta(status="analyzing")
        info = ft.probe(src)
        run.meta(source=os.path.basename(src), source_sha256=sha256(src), probe=info)
        run.log("probe", f"{info['duration']:.1f}s, {info['width']}x{info['height']}, audio={info['has_audio']}")
        if not info["has_audio"]:
            raise ValueError("The file has no audio track, so there is nothing to transcribe.")
        if info["duration"] > MAX_SOURCE_MIN * 60:
            raise ValueError(f"Recording is {info['duration']/60:.0f} min; this deployment accepts up to {MAX_SOURCE_MIN:.0f} min.")
        rms0 = ft.rms_frames(ft.load_pcm(src))
        run.save("waveform.json", dict(duration=info["duration"], peaks=ft.waveform(rms0)))
        run.log("transcribe", "Transcribing with word timestamps (faster-whisper, runs on this server)...")
        def _partial(ws):
            run.save("transcript_partial.json", dict(words=ws[-400:], upto=ws[-1]["end"] if ws else 0, count=len(ws)))
        mode = run.meta().get("lang_mode", "auto")
        tr = transcribe(src, on_words=_partial, mode=mode)
        run.save("transcript.json", tr)
        run.log("transcribe", f"{len(tr['words'])} words, language={tr['language']} ({tr['language_prob']:.0%}), mode={tr['mode']}, model={tr['model']} on {tr.get('device')} (batched)")
        if not tr["words"]:
            raise ValueError("No speech was detected in this recording.")
        rms = ft.rms_frames(ft.load_pcm(src))
        import numpy as _np
        _np.save(run.path("rms.npy"), rms)  # cached so the UI can get exact length estimates instantly
        audio_analysis.classify_words(tr["words"], rms)
        run.save("transcript.json", tr)
        units = planner.make_units(tr["words"])
        ac = audio_analysis.analyze_units(units, rms)
        untrans = audio_analysis.untranscribed_speech(tr["words"], rms, info["duration"])
        if any(r["audible"] for r in untrans):
            run.log("recover", f"{sum(r['audible'] for r in untrans)} faint stretch(es) have enough SNR but no transcript: "
                               "boosting and re-transcribing them on their own")
            rec = audio_analysis.recover_faint_speech(tr["words"], ft.load_pcm(src), untrans,
                                                      lambda clip: transcribe(clip, language=tr["language"], mode=mode)["words"])
            for r in rec:
                run.log("recover", f"Recovered {r['recovered_words']} words at {r['start']:.1f}s after boosting: keeping it, boosted and captioned")
            if rec:
                run.save("transcript.json", tr)
                units = planner.make_units(tr["words"])
                ac = audio_analysis.analyze_units(units, rms)
                run.save("units.json", units)
                untrans = audio_analysis.untranscribed_speech(tr["words"], rms, info["duration"])
        ac["untranscribed"] = untrans
        run.save("acoustics.json", ac)
        for r in ac["untranscribed"]:
            run.log("acoustics", f"Faint speech with no transcribable words at {r['start']:.1f}-{r['end']:.1f}s "
                                 f"(SNR {r['snr_db']} dB): removed and marked" + ("; flagged for human review" if r["audible"] else ""))
        run.save("units.json", units)
        run.save("acoustics.json", ac)
        faint = [u for u in units if u["speech"] != "main"]
        run.log("acoustics", f"lecturer level {ac['main_level_db']} dBFS, room noise {ac['noise_floor_db']} dBFS; "
                             f"{len(faint)} faint audience segment(s): " +
                             ", ".join(f"#{u['id']} {u['speech']} (SNR {u['snr_db']} dB)" for u in faint))
        nf_all, nf_cut = audio_analysis.isolate_fillers(tr["words"], units, rms)
        run.save("units.json", units)
        run.log("fillers", f"{nf_all} filler words heard; {nf_cut} stand alone between silences and will be cut, "
                           f"{nf_all - nf_cut} sit inside fluent speech and stay (cutting them would make jump cuts)")
        prefs = load_prefs()
        p = planner.plan(units, tr["words"], prefs, log=run.log)
        run.save("plan.json", p)
        kept = sum(1 for d in p["clean"] if d["keep"])
        run.log("plan", f"planner={p['planner']}: keep {kept}/{len(units)} sentences, {len(p['reels'])} reel(s), "
                        f"recap {len(p['recap']['units'])} sentences (~{p['recap']['est_seconds']}s)")
        run.save("jobs.json", job_specs(units, p))
        run.meta(status="awaiting_approval")
        run.log("approval", "Plan ready. Waiting for a human to review and approve before anything is exported.")
    except Exception as e:
        run.meta(status="error", error=str(e))
        run.log("error", f"{type(e).__name__}: {e}")
        traceback.print_exc()


def job_specs(units, p):
    clean_keep = [d["unit"] for d in p["clean"] if d["keep"]]
    gains = {d["unit"]: d["boost_db"] for d in p["clean"] if d.get("keep") and d.get("boost_db")}
    jobs = [dict(name="clean_lecture", kind="clean", platform="youtube_16x9", units=clean_keep, gains=gains,
                 title=None, label="Clean full lecture (fillers, pauses, inaudible questions handled)")]
    for k, r in enumerate(p["reels"]):
        jobs.append(dict(name=f"reel_{k + 1}_{r['type']}", kind="reel", platform="shorts_9x16", units=r["units"],
                         gains={}, title=r["title"], label=f"Reel: {r['title']}"))
    jobs.append(dict(name="recap_60s", kind="recap", platform="shorts_9x16",
                     units=[c["unit"] for c in p["recap"]["units"]], gains={},
                     title="Lecture in 60 seconds · excerpts in original order", label="Lecture in 60 seconds (Shorts)"))
    return jobs


def _overlays(job, segs, words, units, out_dur, caption_shift=0.0, max_words=4, untranscribed=None):
    ow = E.output_words(segs, words, units)
    for w in ow:
        w["start"] = max(0.0, w["start"] + caption_shift); w["end"] = max(w["start"] + 0.05, w["end"] + caption_shift)
    caps = C.chunk_words(ow, max_words=max_words)
    ovs = list(caps)
    if job["title"]:
        ovs.append(dict(start=0.0, end=out_dur, text=job["title"], pos="top"))
    if job["kind"] == "clean":
        kept = set(job["units"])
        spans = [u["end"] for u in units if u["speech"] == "faint_inaudible" and u["id"] not in kept]
        spans += [r["end"] for r in (untranscribed or [])]
        for end in sorted(spans):
            t = E.source_to_output(segs, end)
            ovs.append(dict(start=t, end=min(out_dur, t + 3.0), text="[Inaudible student question removed]", pos="top"))
    return ow, caps, ovs


def produce(run: Run, approved, options):
    try:
        run.meta(status="rendering", approved_jobs=approved, options=options)
        src = run.path(run.meta()["upload"])
        words, units = _ctx(run)
        jobs = {j["name"]: j for j in run.load("jobs.json")}
        rms = ft.rms_frames(ft.load_pcm(src))
        dur = ft.probe(src)["duration"]
        has_video = ft.probe(src)["has_video"]
        music = None
        if options.get("music"):
            music = ft.make_music_bed(run.path("music_bed.wav"), dur + 2)
            run.log("music", "Generated a royalty-free ambient bed (synthesised sine pad), ducked under speech.")
        tr0 = run.load("transcript.json") or {}
        vmode = run.meta().get("lang_mode", "auto")
        verify = lambda path: transcribe(path, size=None if vmode == "hi-en" else VERIFY_MODEL, mode=vmode,
                                         language=tr0.get("language") if vmode != "hi-en" else None)["words"]
        results = {}
        for name in approved:
            job = jobs[name]
            results[name] = _render_loop(run, job, words, units, rms, dur, has_video, src, music, verify, options)
            run.save("results.json", results)
        run.save("results.json", results)
        run.meta(active=None)
        bad = [n for n, r in results.items() if r["status"] != "passed"]
        run.meta(status="done", needs_review=bad)
        run.log("done", "All outputs passed every check." if not bad else f"Done. Needs human review: {bad}")
    except Exception as e:
        run.meta(status="error", error=str(e))
        run.log("error", f"{type(e).__name__}: {e}")
        traceback.print_exc()


def _render_loop(run, job, words, units, rms, dur, has_video, src, music, verify, options):
    name, platform = job["name"], job["platform"]
    unit_ids = list(job["units"])
    state = dict(gain_db=0.0, ceiling_db=-1.5, caption_shift=0.0, max_pause=float(options.get("max_pause", 1.0)), max_words=4)
    drop_fillers = bool(options.get("drop_fillers", True))
    history, fix_log = [], []
    for it in range(1, MAX_ITERS + 1):
        run.meta(active=dict(job=name, label=job["label"], iteration=it, phase="planning cuts"))
        segs = E.build_edl(words, units, unit_ids, rms, max_pause=state["max_pause"], duration=dur, gains=job["gains"],
                           drop_fillers=drop_fillers)
        mv = E.midword_violations(segs, words)
        if mv:
            run.log("check", f"{name} v{it}: {len(mv)} cut(s) would land mid-word ({', '.join(v['word'] for v in mv[:4])}); snapping to word edges")
            segs = E.fix_midword(segs, words, mv)
        out_dur = E.total_duration(segs)
        ow, caps, ovs = _overlays(job, segs, words, units, out_dur, state["caption_shift"], state["max_words"],
                                  (run.load("acoustics.json") or {}).get("untranscribed"))
        ver = run.next_edl_version()
        run.save(f"edl_v{ver}.json", dict(job=name, iteration=it, platform=platform, units=unit_ids, state=state,
                                          segments=[{k: s[k] for k in ("start", "end", "gain_db", "unit")} for s in segs],
                                          overlays=ovs, expected_duration=out_dur))
        out = run.path("out", f"{name}.mp4")
        run.log("render", f"{name} v{it}: {len(segs)} cuts -> {out_dur:.1f}s {ft.PLATFORMS[platform]['label']} (edl_v{ver})")
        prog = run.path(f"progress_{name}.txt")
        run.meta(active=dict(job=name, label=job["label"], iteration=it, phase="rendering", expected=out_dur,
                             progress_file=os.path.basename(prog), cuts=len(segs)))
        ft.render(src, segs, ovs, out, platform, run.path("ovl", name), focus=float(options.get("focus", 0.5)), frame=options.get("frame", "fit"),
                  gain_db=state["gain_db"], music=music, has_video=has_video, ceiling_db=state["ceiling_db"], progress_path=prog)
        run.meta(active=dict(job=name, label=job["label"], iteration=it, phase="checking (re-listening to its own output)", expected=out_dur))
        res = K.check_render(out, out_dur, platform, caps, ow, transcribe_fn=verify)
        failed = [r for r in res if not r["ok"]]
        history.append(dict(iteration=it, edl=f"edl_v{ver}.json", checks=res))
        run.save(f"checks_{name}.json", history)
        run.log("check", f"{name} v{it}: " + "; ".join(f"{'PASS' if r['ok'] else 'FAIL'} {r['name']} ({r['detail']})" for r in res),
                ok=not failed)
        if not failed:
            return dict(status="passed", iterations=it, file=f"out/{name}.mp4", duration=out_dur, label=job["label"],
                        checks=res, fixes=fix_log)
        if it == MAX_ITERS:
            break
        fixes = []
        for r in failed:
            if r["name"] == "caption_sync" and r.get("coverage", 0) >= 0.5:
                state["caption_shift"] = round(state["caption_shift"] + r["value"], 3)
                fixes.append(f"shift captions {r['value']:+.2f}s")
            elif r["name"] == "audio_clipping":
                over = r["value"] - K.PEAK_MAX
                state["ceiling_db"] = round(state["ceiling_db"] - max(1.0, over + 0.5), 1)
                fixes.append(f"lower limiter ceiling to {state['ceiling_db']} dBFS (true peak was {r['value']})")
            elif r["name"] == "loudness" and r.get("value") is not None:
                state["gain_db"] += max(-6, min(6, K.LUFS_TARGET - r["value"])); fixes.append("re-level loudness")
            elif r["name"] in ("platform_length",) and len(unit_ids) > 1:
                if state["max_pause"] > 0.6:
                    state["max_pause"] = 0.6; fixes.append("shorten pauses longer than 0.6s")
                else:
                    dropped = unit_ids.pop(); fixes.append(f"drop last sentence #{dropped} to fit platform limit")
            elif r["name"] == "caption_layout":
                state["max_words"] = max(2, state["max_words"] - 1); fixes.append("shorter caption phrases")
        if not fixes:
            break
        fix_log.append(f"v{it}: " + ", ".join(fixes))
        run.log("fix", f"{name}: " + ", ".join(fixes) + f" -> re-render (iteration {it + 1}/{MAX_ITERS})")
    run.log("review", f"{name}: still failing after {len(history)} iteration(s); flagged for human review, not hidden.")
    return dict(status="needs_review", iterations=len(history), file=f"out/{name}.mp4", duration=out_dur,
                failed=[r["name"] for r in history[-1]["checks"] if not r["ok"]], label=job["label"],
                checks=history[-1]["checks"], fixes=fix_log)


def estimate(run: Run, max_pause=1.0, drop_fillers=True):
    """Exact output lengths from the same cut-list builder the renderer uses (not a word-count guess)."""
    import numpy as np
    words, units = _ctx(run)
    try:
        rms = np.load(run.path("rms.npy"))
    except FileNotFoundError:
        rms = ft.rms_frames(ft.load_pcm(run.path(run.meta()["upload"])))
        np.save(run.path("rms.npy"), rms)
    dur = (run.meta().get("probe") or {}).get("duration")
    out = {}
    for j in run.load("jobs.json") or []:
        segs = E.build_edl(words, units, j["units"], rms, max_pause=max_pause, duration=dur, gains=j["gains"],
                           drop_fillers=drop_fillers)
        out[j["name"]] = dict(seconds=E.total_duration(segs), cuts=max(0, len(segs) - 1))
    return dict(source_seconds=dur, outputs=out, max_pause=max_pause)


def human_override(run: Run, unit_id, keep):
    """A human toggled a sentence. Record it in the plan and in long-term memory."""
    p = run.load("plan.json")
    units = run.load("units.json")
    for d in p["clean"]:
        if d["unit"] == unit_id:
            d["keep"] = bool(keep)
            d["reason"] = f"Human override: {'keep' if keep else 'drop'}."
    run.save("plan.json", p)
    run.save("jobs.json", job_specs(units, p))
    prefs = load_prefs()
    txt = units[unit_id]["text"][:80]
    prefs.setdefault("notes", []).append(f"Editor chose to {'KEEP' if keep else 'DROP'} a line like: \"{txt}\"")
    prefs["notes"] = prefs["notes"][-50:]
    save_prefs(prefs)
    run.log("memory", f"Human override saved: unit #{unit_id} -> {'keep' if keep else 'drop'} (remembered for future plans)")
