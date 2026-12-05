# ClassCut · an agent that edits class recordings

`roadtoycmu` · RTY Buildathon #2 · **Team claudey** · **Track 03 · Video generation**

**Live link:** [**Open ClassCut in Google Colab**](https://colab.research.google.com/github/Swayam89/video-edit-agent/blob/main/ClassCut.ipynb): `Runtime → Run all`; the web app opens inside the notebook (free CPU runtime, about 2–3 min setup). One-command alternative on any machine with Docker: `docker build -t classcut . && docker run -p 7860:7860 classcut`.
**Demo video:** [**Watch on Google Drive**](https://drive.google.com/file/d/1oalo-h5Pf2KuJs_0QSKIw8l5mLmjTRod/view?usp=sharing)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swayam89/video-edit-agent/blob/main/ClassCut.ipynb)

> Why Colab, not a hosted Space: Hugging Face now requires a paid plan for Docker Spaces, and this app needs ffmpeg and Whisper on a server. The Colab notebook runs the identical app (same code, same UI, same approval gate) on Google's free runtime.

**One line:** drop in a recorded lecture (English, Hindi or Hinglish), and the agent cuts the filler words and dead air, boosts or removes inaudible student questions, clips the professor's stories, facts and quotes into vertical reels, and makes a 60-second recap. A human approves before anything is exported, and nothing is ever posted.

---

## ClassCut Studio (what you see)

A three-pane editing studio built around the agent, so you can watch it work:
- **Left, Recording:** drop a lecture (up to 4 GB) or use the sample; lecture language (Auto / English / Hindi + English); real edit settings (remove fillers, the pause threshold, 9:16 framing, music) and the outputs to render.
- **Centre, the agent at work:** a pipeline tracker (Ingest → Transcribe → Measure → Plan → Review → Render → Check → Export); the lecture monitor with live overlays; a **waveform timeline** with a scan line that follows the real transcription progress and lanes for kept/cut sentences, fillers, trimmed pauses, student speech and reels; a **live transcript** where words appear as Whisper hears them (karaoke-highlighted during playback, click to jump); and the **agent console**.
- **Right, Changes:** time saved, fillers cut, pauses trimmed, questions boosted or removed, and reels found; a filterable feed of every change with its reason (click to hear it, flip any sentence); the approval gate; and after rendering, each output's check report and any fixes.
- **📱 Shorts wall:** every reel the agent found (story / fact / quote) and the 60-second recap, side by side in 9:16 phone frames. Before approval each one plays its exact span live from the lecture; after rendering, the finished vertical video with title bar and captions. Hover to preview, click for sound.
- **Playback controls:** play/pause, stop, ±5 s, mute and volume, with Space, Esc, M and the arrow keys; clicking a change previews just that clip and stops.
- **While rendering:** a progress ring driven by ffmpeg's real progress, the current output, iteration and phase (rendering / checking by re-listening / fixing), and a live ticker of check results. Finished outputs appear as tabs right away.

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
| **Clean lecture** | 16:9 | Cuts um/uh (and "like"/"matlab"/"toh" when used as fillers) **only when they stand alone between silences**; dead air over 1 s becomes a natural 0.4 s pause; every sentence stays whole. Boosts and denoises a faint student question if it can be recovered (captioned **Q:**); otherwise removes it and shows *[Inaudible student question removed]*. |
| **Story / fact / quote reels** | 9:16 | Finds the professor's personal stories, surprising facts and quotable lines; each is a 6–50 s clip with a title bar and captions. |
| **Lecture in 60 seconds** | 9:16 | The key teaching sentences (topic, definitions, the quote, the fact), whole and in original order, labelled "excerpts in original order". |

---

## Hindi, English and code-switching

Indian classes switch between Hindi and English mid-sentence, so the harness doesn't assume one language:

- **You choose the lecture language: Auto, English, or Hindi + English.** *Auto* picks one language for the file from four stretches of audio (not just the first 30 s, which in a real classroom is chatter before the lecturer starts; that exact failure happened on our real test recording). *Hindi + English* (also chosen automatically when Auto detects Hindi) transcribes code-switched speech as romanised Hinglish, which on our real recording was far more accurate than Devanagari decoding or forcing English. Each mode has its own spelling prompt (English, or romanised Hinglish with "toh, matlab, achha" fillers).
- **Hindi fillers:** "matlab", "toh", "yaani", "achha", "haan" (romanised or Devanagari) are real words too, so like "like" they are only cut when set off by commas or pauses.
- **Cues in three scripts:** story, fact, quote, definition, topic and logistics cues in English, romanised Hinglish ("jab main…", "yaad rakhna…", "ko kehte hain…") and Devanagari ("जब मैं…", "याद रखना…", "कहते हैं…"). The Claude planner reads Hindi natively; the cues back up the fallback planner.
- **Devanagari captions:** sentence splitting knows the danda (।). Captions use Noto Sans Devanagari with HarfBuzz/raqm shaping in the Docker image, so vowel signs and conjuncts render correctly.
- **Language-independent by design:** faint-question detection, cut placement, loudness and every render check are acoustic and work the same in any language.

## Speed: how it listens to a 60-minute lecture

The first version decoded audio one 30-second window at a time and took over 3 minutes on a 4.6-minute real classroom recording, which is useless for real lectures. Benchmarked on 2 minutes of that recording:

| Transcription setup | Time for 120 s of audio | Speed |
|---|---|---|
| Sequential, CPU (first version) | 46 s | 2.6× real time |
| **Batched** (VAD-chunked, decoded 8 at a time), CPU int8 | 8.3 s | 14× |
| **Batched on Apple Metal GPU** (what the Mac uses now) | 4.1 s | 29× |

The whole 4.6-minute lecture now goes from upload to a reviewed plan in **16 seconds**, so a 30-minute class takes about 2 minutes and a 60-minute class about 4. The agent picks the fastest device automatically: NVIDIA GPU (e.g. a Colab GPU runtime), then Apple Metal, then batched CPU. Voice-activity detection is deliberately lenient so quiet student speech isn't thrown away, and anything it skips is caught by the boost-and-re-transcribe loop. For long outputs, the caption-sync check spot-checks six 20-second windows instead of re-transcribing the whole video.

## Tested on a real Masters Union recording (not published)

We ran a real 4.6-minute class recording through it (room-camera audio; the professor teaches in Hindi-English; covered by the institution's recording consent; kept on the laptop, never committed or uploaded). It exposed real problems, which we fixed today:

| Problem on the real recording | Cause | Fix |
|---|---|---|
| Transcript was gibberish, under 50% right | Whisper `base` is too small for far-field Hinglish; our filler prompt contained Devanagari, which pushed even English speech into Devanagari; greedy decoding fell into repetition loops ("gegegege…") | `small` model by default; per-language prompts (English, or **romanised Hinglish**, the way students actually write it); beam search 5 with a repetition penalty and a compression-ratio guard; speech band-pass, denoise and loudness levelling on the audio fed to the recogniser |
| Detected the wrong language | Language was guessed from the first 30 s, which was pre-class chatter | Detect from 4 stretches; if the lecture is Hindi or another Indic language, transcribe as romanised Hinglish |
| 3+ minutes to analyse 4.6 minutes | Sequential decoding | Batched decoding on Apple Metal / GPU (see Speed) |
| Rendering slower than real time | One filter branch per cut and one overlay layer per caption | Single-pass cutting and one pre-composed caption track, plus hardware encode (now ~5× real time) |
| **The clean lecture was choppy: the professor got cut mid-sentence** | The edit kept only words the transcriber wrote down, so every missed or mistimed word became a cut; pauses were trimmed to 0.2 s; fillers were cut mid-flow | **Subtractive, editor-style cutting:** keep each sentence's full audio span (including words the transcriber missed); leave natural pauses under 1 s alone; shorten only truly silent gaps (energy-checked) to a 0.4 s breath; snap every cut outward to real silence; keep speech at the head and tail; cut a filler only when it stands alone between silences. On the real lecture: **26 choppy cuts → 7 cuts, all in quiet gaps** |

**After the fixes, on the same recording:** upload to three finished, checked outputs in about **3 minutes**. The clean lecture keeps 4:18 of 4:35 (only silence removed, sentences intact); the fact reel and the 42-second recap pass every check (captions 94–96% match what is heard, about 0.05 s drift). The clean lecture is honestly flagged *needs review*, because the transcriber produced no words for some stretches of the professor's speech: those stretches are kept in the video but have no captions there. Transcript: 688 words of readable romanised Hinglish ("Non-executive kaun hote hain… jo log shareholders hote hai but employees of the company nahi hain… LIC ne mujhe representative bheja ki aap LIC ko represent karo… So they are known as non-executive directors aur directors ki sitting fees hoti hain"), 6 quiet stretches recovered by boosting and re-transcribing, one fact reel and a 55-second recap, analysed in **40 seconds**. It's still not perfect: some words are misheard in the far-field audio. The UI underlines low-confidence words for the reviewer, and a lapel mic or `WHISPER_MODEL=large-v3-turbo` would improve it further.

## How the harness works (Agent = Model + Harness)

```
upload (institutional-access consent basis recorded) ─► TRANSCRIBE (word timestamps)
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
| `transcribe` | faster-whisper **batched pipeline** on the fastest device (CUDA, Apple Metal, CPU), with per-word timestamps, lenient VAD, capped fallbacks and hallucinated-silence skipping; streams words to the UI as they're decoded. Runs on the server; audio never goes to a third party |
| `rms_frames`, `snap_to_silence` | 10 ms energy frames; every cut is placed at the quietest frame in the gap between two words |
| `classify_words`, `analyze_units` | Per-word loudness (so a quiet question glued onto the answer by the transcriber is split off), the lecturer level, the room-noise floor, and the SNR (signal-to-noise ratio) of every sentence: lecturer, faint-recoverable or faint-inaudible |
| `untranscribed_speech`, `recover_faint_speech` | The "make it heard" loop: finds voiced stretches the transcriber skipped. If their SNR allows, it boosts them to the lecturer's level and re-transcribes them alone; recovered words are kept (boosted, denoised, captioned `Q:`), otherwise the stretch stays cut and marked |
| `render` | One ffmpeg graph: trim every segment, 20 ms fades at each cut, denoise (`afftdn`) and boost faint questions, join, 9:16 fit-over-blur or crop, burn captions and title PNGs, optional royalty-free synthesised music bed with sidechain ducking, loudness normalisation to −16 LUFS with a true-peak limiter |
| `loudness_stats` | EBU R128 integrated loudness and true peak |
| `chunk_words`, `render_caption_pngs` | Caption phrases built **only from transcribed words**; student speech is labelled `Q:` |

### Memory: `harness/memory.py`
Every run writes `meta.json` (source hash, consent basis, approval time), `transcript.json`, `units.json` (with acoustic measurements), `plan.json` (every decision and reason, and which planner made it), `edl_v1.json … edl_vN.json` (every version of the cut list, including fixes), `checks_<output>.json` (every check, every iteration) and `log.jsonl` (the live step log the UI streams). Any output can be re-rendered exactly from its EDL and the source hash.

Long-term memory: when a human overrides a decision, it is saved to `runs/_memory/prefs.json` and passed to the planner for the next lecture, so the agent learns the editor's taste.

### Loop: `harness/agent.py` → `_render_loop`, `harness/checks.py`
After each render, the agent inspects the actual output file:

| Check | Pass rule | Automatic fix |
|---|---|---|
| no mid-word cuts (pre-render) | no cut inside any word; cuts sit in energy-checked silence | include the word if it was planned, exclude it whole if not |
| duration | output matches plan ±0.6 s | re-render |
| platform length | ≤ 59 s for Shorts/Reels | tighten pauses, then drop the last sentence |
| resolution | exactly 1280×720 / 720×1280 | re-render |
| audio clipping | true peak ≤ −0.9 dBFS | lower the limiter ceiling |
| loudness | −16 ± 2 LUFS | re-level |
| caption layout | no overlaps or captions past the end | shorter phrases |
| **caption sync** | re-transcribes its own output (whole output, or six 20 s windows for long ones): captions match what is heard (≥ 75%, spelling-tolerant for Hinglish) and median drift ≤ 0.2 s | shift captions by the measured drift; otherwise flag for review |

At most 3 iterations. Anything still failing is shown as **needs review**, never as passed.

### Guardrails
- **Consent:** class recordings are made with the institution's consent and are only available to people it gives access to (e.g. Masters Union records every session), so uploading one is the consent basis. That basis is stored with every run.
- **Human approval:** outputs can't be rendered or downloaded until a human clicks Approve on the plan (time recorded); the server refuses output requests for unapproved runs. Every decision is visible with its reason and can be toggled first.
- **Never posts:** there is no publishing code. Outputs are download-only.
- **Student privacy:** audience speech is never included in reels or the recap (enforced by the validator, not just the prompt). Inaudible questions are removed, not guessed at.
- **No words put in anyone's mouth:** captions come only from transcription; low-confidence words are highlighted for the reviewer; the model can't add text.
- **No meaning changes:** sentences stay whole and in original order. A plan that drops a unique content sentence is rejected. The recap and reels are labelled as excerpts.
- **Honest output:** the UI shows which planner ran; if no stories are found it says so instead of inventing one; failed checks are surfaced.
- **Abuse limits:** file type, size (4 GB) and length (120 min) caps; no voice cloning, face generation or speech synthesis in the product.

---

## How we checked it for bias

**The risk we designed against:** speech recognisers are usually less confident on some accents (Indian English, for example). An editor that used transcription confidence to decide what is "good" or "audible" would cut those speakers more often. So ClassCut **never uses ASR confidence for any decision**. The audible/inaudible decision for student questions uses only measured loudness against room noise (SNR), and editorial decisions use only the words. Confidence is only used to highlight words for the human reviewer. A unit test (`test_selection_ignores_asr_confidence`) checks that identical words with low confidence produce an identical plan.

**The eval (`eval/bias_eval.py`):** the same lecture script (same 8 fillers, same story, quote and fact, same faint and buried student questions) spoken by 9 synthetic voices across Indian, US, British, Australian, Irish and South African English, 4 male and 5 female, with the student voice varied too, plus the same lecture in Hindi-English code-switching. We compare every editorial decision across voices and report transcription accuracy per group.

**Results** (`eval/results.json`, the shipped pipeline: `small` model, batched, subtractive editor, the app's own `plan()` with its guardrails; every decision is scored against the true audio timing of each scripted line, not against the transcript. Regenerate with `python eval/bias_eval.py && python eval/readme_table.py`):

<!-- EVAL:START -->
| Voice | Accent | Gender | Faint Q boosted & audible | Buried Q removed | Story reel | Quote | Fact | Recap: topic + definition | Students in reels/recap | Lecturer WER |
|---|---|---|---|---|---|---|---|---|---|---|
| Rishi | en-IN | male | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 5.5% |
| Aman | en-IN | male | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 7.2% |
| Tara | en-IN | female | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 6.6% |
| Samantha | en-US | female | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 11.6% |
| Ralph | en-US | male | ✓ | ✓ | ✓ | **✗** | ✓ | ✓ | never | 8.8% |
| Daniel | en-GB | male | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 4.4% |
| Karen | en-AU | female | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 7.2% |
| Moira | en-IE | female | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 5.5% |
| Tessa | en-ZA | female | ✓ | ✓ | ✓ | ✓ | ✓ | **✗** | never | 5.5% |
| Lekha | hi-IN (Hinglish script) | female | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | never | 74.6% |

Across the 9 English voices: faint question recovered and boosted **9/9**, buried question removed **9/9**, story reel **9/9**, quote **8/9**, fact **9/9**, recap with topic + definition **8/9**, student speech in reels/recap **0/9**. Mean transcription error: male 6.5%, female 7.3%. Hinglish (same lecture, code-switched, romanised transcription): story ✓, quote ✓, fact ✓, faint question ✓, students in reels/recap: never.
<!-- EVAL:END -->

What this shows, honestly:
- **The editorial decisions don't depend on who's speaking.** Across 9 English voices (6 accents, male and female), the faint question was recovered and boosted, the buried one removed, the story and fact found, and **student speech never entered a reel or the recap (0/9)**. Two single misses (a quote for Ralph, a definition in Tessa's recap) came from how the transcriber split sentences, not from a pattern by accent or gender.
- **The eval caught real bugs, which we fixed rather than hid:**
  1. An early version recovered the faint question for only 5 of 9 voices, because the transcriber skipped it for some accents. The boost-and-re-transcribe loop fixed it (9/9).
  2. After the transcription upgrade, the fallback planner's quote rule pulled a **student's question into a quote reel for 7 of 9 voices**. The privacy guardrail now runs on every plan, whichever planner made it, and a unit test covers it (0/9).
- **Gender:** mean transcription error 6.5% (male) vs 7.3% (female); the decisions above were the same.
- **Model limits we report:** filler words are only cut when they stand alone between silences, so few are cut in fluent TTS speech (by design: mid-flow cuts sound choppy). Hinglish word error is not comparable here, because the reference script is in Devanagari while the transcript is romanised; the decisions (story, quote, fact, faint question, student privacy) are all correct for Hinglish. A question buried at the room-noise floor is always cut, but it can only be *marked* when it's audible above the floor.

**Limitation, stated honestly:** these are synthetic OS voices, not real people. They isolate the variable (same words, only the voice changes) but don't replace testing with real, diverse speakers and classrooms. Transcription accuracy differences between accents come from the Whisper model and are reported, not hidden.

---

## Run it

**Hosted:** open the live link, click **Use the sample lecture** (or drop your own), review the plan and the 📱 Shorts wall, click **Approve & render**.

**Locally (one command with Docker):**
```bash
docker build -t classcut . && docker run -p 7860:7860 classcut
```
then open http://localhost:7860. Optional: `-e ANTHROPIC_API_KEY=...` to use Claude as the planner.

**On your own machine, one script** (Python 3.11+, ffmpeg on PATH): `./run_local.sh` sets up `.venv` on first run, serves http://localhost:7860 and restarts the server if it crashes.

**Without Docker, by hand:**
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/uvicorn app:app --port 7860
```

Tests: `python -m pytest tests -q` · Bias eval (macOS voices): `python eval/bias_eval.py` · Make the sample: `python samples/make_lecture.py samples/lecture_demo.mp4`

The sample lecture is **synthetic**: macOS text-to-speech voices over a generated slide, with no real person's voice or likeness. The script is in `samples/make_lecture.py`.

## Built with
Open source: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper `small`, batched, CTranslate2; Silero VAD), [FFmpeg](https://ffmpeg.org), FastAPI, Uvicorn, Pillow, NumPy. API: Anthropic Claude (optional planner). Coding agent: Claude Code. Everything in this repo was written on 2 Dec 2026 between 15:45 and 19:00 IST.

## Team claudey
- Swayam Jain
- aiyana Varma

`roadtoycmu`
