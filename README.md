# ClassCut · an agent that edits class recordings

`roadtoycmu` · RTY Buildathon #2 · **Team claudey** · **Track 03 · Video generation**

**Live link:** [**Open ClassCut in Google Colab**](https://colab.research.google.com/github/Swayam89/video-edit-agent/blob/main/ClassCut.ipynb): `Runtime → Run all`; the web app opens inside the notebook (free CPU runtime, about 2–3 min setup). One-command alternative on any machine with Docker: `docker build -t classcut . && docker run -p 7860:7860 classcut`.
**Demo video (1–2 min):** _link goes here_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swayam89/video-edit-agent/blob/main/ClassCut.ipynb)

> Why Colab, not a hosted Space: Hugging Face now requires a paid plan for Docker Spaces, and this app needs ffmpeg and Whisper on a server. The Colab notebook runs the identical app (same code, same UI, same approval gate) on Google's free runtime.

**One line:** drop in a recorded lecture (English, Hindi or Hinglish), and the agent cuts the filler words and dead air, boosts or removes inaudible student questions, clips the professor's stories, facts and quotes into vertical reels, and makes a 60-second recap. A human approves before anything is exported, and nothing is ever posted.

---

## The problem

Every class at Masters Union is recorded, but almost nobody rewatches them. The recordings are long and uneven:

- **Filler and dead air:** "um", "uh", "so, like," and 3-second pauses while the professor writes on the board. In a 60-minute lecture, that adds up to several minutes of nothing, at exactly the moments when attention is already low.
- **Inaudible questions:** the professor wears the mic, so a student's question from the back of the room is barely audible, and the answer that follows makes no sense without it.
- **The best moments are buried:** a professor's personal story, a surprising fact or a line worth remembering is what students actually share and remember, but nobody scrubs an hour of video to find it.
- **Students want Shorts-length:** many would watch a 60-second recap of a lecture they missed, but would never sit through the recording itself.

Doing this by hand takes a video editor roughly an hour per lecture. That's why it never happens.

**Why it needs an agent, not a prompt:** a language model can tell a story from a definition, but it can't hear that a question was too quiet, can't cut video, and can't tell whether its own captions drifted out of sync. ClassCut gives the model tools to act, memory to stay reproducible, a loop that re-listens to its own output and fixes it, and guardrails so it can't misrepresent the professor or expose students.

---

## What it produces from one recording

| Output | Format | What the agent does |
|---|---|---|
| **Clean lecture** | 16:9 | Cuts um/uh, and "like"/"you know" only when used as fillers. Shortens pauses to about 0.2 s. Boosts and denoises a faint student question if it can be recovered (captioned **Q:**); otherwise removes it and shows *[Inaudible student question removed]*. |
| **Story / fact / quote reels** | 9:16 | Finds the professor's personal stories, surprising facts and quotable lines; each is a 6–50 s clip with a title bar and captions. |
| **Lecture in 60 seconds** | 9:16 | The key teaching sentences (topic, definitions, the quote, the fact), whole and in original order, labelled "excerpts in original order". |

---

## Hindi, English and code-switching

Indian classes switch between Hindi and English mid-sentence, so the harness doesn't assume one language:

- **Transcription follows the switch:** faster-whisper runs with per-segment language detection (`multilingual=True`) instead of locking to the language of the first 30 seconds, with a mixed filler prompt ("um, uh, like… toh, matlab, achha… तो, मतलब"). For Hindi-heavy lectures, set `WHISPER_MODEL=small`; `base` is weak on Hindi (see the eval below).
- **Hindi fillers:** "matlab", "toh", "yaani", "achha", "haan" (romanised or Devanagari) are real words too, so like "like" they are only cut when set off by commas or pauses.
- **Cues in three scripts:** story, fact, quote, definition, topic and logistics cues in English, romanised Hinglish ("jab main…", "yaad rakhna…", "ko kehte hain…") and Devanagari ("जब मैं…", "याद रखना…", "कहते हैं…"). The Claude planner reads Hindi natively; the cues back up the fallback planner.
- **Devanagari captions:** sentence splitting knows the danda (।). Captions use Noto Sans Devanagari with HarfBuzz/raqm shaping in the Docker image, so vowel signs and conjuncts render correctly.
- **Language-independent by design:** faint-question detection, cut placement, loudness and every render check are acoustic and work the same in any language.

## How the harness works (Agent = Model + Harness)

```
upload ─► consent attestation ─► TRANSCRIBE (word timestamps)
       ─► ACOUSTIC ANALYSIS (lecturer level, room noise, SNR of every sentence)
       ─► PLAN (Claude, or deterministic fallback) ─► GUARDRAIL VALIDATION
       ─► HUMAN REVIEW: every sentence with KEEP/DROP + reason, click to hear it, toggle any decision
       ─► APPROVE (name recorded)
       ─► for each output:  EDL ─► pre-check (no mid-word cuts) ─► RENDER ─► VERIFY ─► FIX ─► (≤3 iterations)
       ─► downloadable files + full audit trail on disk
```

### Model (the brain): `harness/planner.py`
The planner decides three things, each with a written reason: (1) keep/drop per sentence, (2) which spans are reels and of what type, and (3) which sentences make the recap. It uses **Claude** (`claude-sonnet-5-5` via the Anthropic API) when `ANTHROPIC_API_KEY` is set. Otherwise it uses a **deterministic heuristic planner** (cue phrases for stories, facts and quotes; definition and topic cues for the recap; retake detection by text similarity). Both share one JSON contract. If Claude's output fails validation, that part falls back to the heuristic and the log says so.

The model never chooses timestamps, never writes caption text, and never reorders anything. Code does all of that from the word timestamps.

### Tools: `harness/ffmpeg_tools.py`, `transcribe.py`, `audio_analysis.py`, `captions.py`
| Tool | What it does |
|---|---|
| `transcribe` | faster-whisper (runs on the server; audio never goes to a third party) with per-word timestamps |
| `rms_frames`, `snap_to_silence` | 10 ms energy frames; every cut is placed at the quietest frame in the gap between two words |
| `classify_words`, `analyze_units` | Per-word loudness (so a quiet question glued onto the answer by the transcriber is split off), the lecturer level, the room-noise floor, and the SNR (signal-to-noise ratio) of every sentence: lecturer, faint-recoverable or faint-inaudible |
| `untranscribed_speech`, `recover_faint_speech` | The "make it heard" loop: finds voiced stretches the transcriber skipped. If their SNR allows, it boosts them to the lecturer's level and re-transcribes them alone; recovered words are kept (boosted, denoised, captioned `Q:`), otherwise the stretch stays cut and marked |
| `render` | One ffmpeg graph: trim every segment, 20 ms fades at each cut, denoise (`afftdn`) and boost faint questions, join, 9:16 fit-over-blur or crop, burn captions and title PNGs, optional royalty-free synthesised music bed with sidechain ducking, loudness normalisation to −16 LUFS with a true-peak limiter |
| `loudness_stats` | EBU R128 integrated loudness and true peak |
| `chunk_words`, `render_caption_pngs` | Caption phrases built **only from transcribed words**; student speech is labelled `Q:` |

### Memory: `harness/memory.py`
Every run writes `meta.json` (source hash, consent attestation, approver and time), `transcript.json`, `units.json` (with acoustic measurements), `plan.json` (every decision and reason, and which planner made it), `edl_v1.json … edl_vN.json` (every version of the cut list, including fixes), `checks_<output>.json` (every check, every iteration) and `log.jsonl` (the live step log the UI streams). Any output can be re-rendered exactly from its EDL and the source hash.

Long-term memory: when a human overrides a decision, it is saved to `runs/_memory/prefs.json` and passed to the planner for the next lecture, so the agent learns the editor's taste.

### Loop: `harness/agent.py` → `_render_loop`, `harness/checks.py`
After each render, the agent inspects the actual output file:

| Check | Pass rule | Automatic fix |
|---|---|---|
| no mid-word cuts (pre-render) | no cut inside any word | include the word if it was planned, exclude it whole if not |
| duration | output matches plan ±0.6 s | re-render |
| platform length | ≤ 59 s for Shorts/Reels | tighten pauses, then drop the last sentence |
| resolution | exactly 1280×720 / 720×1280 | re-render |
| audio clipping | true peak ≤ −0.9 dBFS | lower the limiter ceiling |
| loudness | −16 ± 2 LUFS | re-level |
| caption layout | no overlaps or captions past the end | shorter phrases |
| **caption sync** | re-transcribes its own output: ≥ 80 % of caption words actually heard, median drift ≤ 0.2 s | shift captions by the measured drift |

At most 3 iterations. Anything still failing is shown as **needs review**, never as passed.

### Guardrails
- **Consent:** upload requires attesting the recording is covered by the institution's recording consent (Masters Union records every session); the attestation is stored with the run.
- **Human approval:** outputs can't be rendered or downloaded until a named human approves the plan. Every decision is visible with its reason and can be toggled first.
- **Never posts:** there is no publishing code. Outputs are download-only.
- **Student privacy:** audience speech is never included in reels or the recap (enforced by the validator, not just the prompt). Inaudible questions are removed, not guessed at.
- **No words put in anyone's mouth:** captions come only from transcription; low-confidence words are highlighted for the reviewer; the model can't add text.
- **No meaning changes:** sentences stay whole and in original order. A plan that drops a unique content sentence is rejected. The recap and reels are labelled as excerpts.
- **Honest output:** the UI shows which planner ran; if no stories are found it says so instead of inventing one; failed checks are surfaced.
- **Abuse limits:** file type, size (400 MB) and length (25 min on the free host) caps; no voice cloning, face generation or speech synthesis in the product.

---

## How we checked it for bias

**The risk we designed against:** speech recognisers are usually less confident on some accents (Indian English, for example). An editor that used transcription confidence to decide what is "good" or "audible" would cut those speakers more often. So ClassCut **never uses ASR confidence for any decision**. The audible/inaudible decision for student questions uses only measured loudness against room noise (SNR), and editorial decisions use only the words. Confidence is only used to highlight words for the human reviewer. A unit test (`test_selection_ignores_asr_confidence`) checks that identical words with low confidence produce an identical plan.

**The eval (`eval/bias_eval.py`):** the same lecture script (same 8 fillers, same story, quote and fact, same faint and buried student questions) spoken by 9 synthetic voices across Indian, US, British, Australian, Irish and South African English, 4 male and 5 female, with the student voice varied too. We compare every editorial decision across voices and report transcription accuracy per group.

_Results: see below (filled in from `eval/RESULTS.md`)._

**Limitation, stated honestly:** these are synthetic OS voices, not real people. They isolate the variable (same words, only the voice changes) but don't replace testing with real, diverse speakers and classrooms. Transcription accuracy differences between accents come from the Whisper model and are reported, not hidden.

---

## Run it

**Hosted:** open the live link, tick the consent box, click **Use the sample lecture** (or upload your own), review, approve.

**Locally (one command with Docker):**
```bash
docker build -t classcut . && docker run -p 7860:7860 classcut
```
then open http://localhost:7860. Optional: `-e ANTHROPIC_API_KEY=...` to use Claude as the planner.

**Without Docker** (Python 3.11+, ffmpeg on PATH):
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/uvicorn app:app --port 7860
```

Tests: `python -m pytest tests -q` · Bias eval (macOS voices): `python eval/bias_eval.py` · Make the sample: `python samples/make_lecture.py samples/lecture_demo.mp4`

The sample lecture is **synthetic**: macOS text-to-speech voices over a generated slide, with no real person's voice or likeness. The script is in `samples/make_lecture.py`.

## Built with
Open source: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper `base`, CTranslate2), [FFmpeg](https://ffmpeg.org), FastAPI, Uvicorn, Pillow, NumPy. API: Anthropic Claude (optional planner). Coding agent: Claude Code. Everything in this repo was written on 2 Dec 2026 between 15:45 and 19:00 IST.

## Team claudey
- Swayam Jain
- aiyana Varma

`roadtoycmu`
