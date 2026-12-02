# Demo video script (target 1:45–1:55)

Record the screen with QuickTime (File → New Screen Recording) or Cmd-Shift-5. Use the app at http://localhost:7860
(fastest) or the Colab notebook. Before recording, open the app once so the speech model is already loaded.

| Time | On screen | Say |
|---|---|---|
| 0:00–0:12 | README top / the app header | "Every class at Masters Union is recorded, but nobody rewatches an hour of 'um', dead air and questions you can't hear. ClassCut is an agent that edits the recording for students." |
| 0:12–0:25 | Tick consent → **Use the sample lecture** → agent log streaming | "I confirm the recording is covered by our recording consent and drop it in. The agent transcribes with word timestamps, in English or Hindi, and measures the audio: lecturer level, room noise, and the signal-to-noise ratio of every sentence." |
| 0:25–0:50 | Plan table: struck-through fillers, the **student (faint, boosted)** row, the **inaudible** row, reels + recap panel. Click one row to play it. | "Here's its plan, with a reason for every decision. Fillers are cut, including 'like' only when it's a filler. This student question is 20 dB quieter but still above the room noise, so it gets boosted. This one is buried in noise, so it's removed and marked, never guessed. It also found the professor's story, a quote and a fact for reels, plus a 60-second recap." |
| 0:50–1:00 | Click **drop** on one sentence, then type a name and **Approve** | "I can override anything, and the agent remembers my choice for the next lecture. Nothing renders until a named human approves, and nothing is ever posted." |
| 1:00–1:20 | Log: render → PASS/FAIL checks → fix lines | "Now the loop. It renders each output, then checks its own work: length, loudness, clipping, cuts mid-word, and caption sync, by re-listening to its own video. If a check fails, it fixes and re-renders, up to three times, and flags anything it can't fix." |
| 1:20–1:38 | Outputs: play the clean lecture at the **Q:** caption and the *[Inaudible question removed]* marker; then the story reel (9:16) and the recap | "The clean lecture went from 89 to 69 seconds. The quiet question is now audible and captioned. Here's the professor's story as a vertical reel, and the whole lecture in under a minute." |
| 1:38–1:52 | README → bias eval table | "We tested fairness: the same lecture in nine voices across six English accents, male and female, plus Hinglish. Decisions never use transcription confidence, which is lower for some accents, so the edit doesn't depend on who's speaking. Built on faster-whisper, ffmpeg and Claude. roadtoycmu." |

Upload: put the video on Google Drive (or YouTube unlisted). Drive: Share → General access → **Anyone with the link → Viewer**.
Open the link in a private/incognito window to check it plays without signing in, then paste it at the top of README.md.
