| Voice | Accent | Gender | Fillers cut (of 8) | Faint Q boosted | Inaudible Q removed + marked | Reels | Story | Quote | Fact | Recap topic+def | Students in reels/recap | Recap s | Lecturer WER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rishi | en-IN | male | 7 | yes | **no** | fact, quote, story | yes | yes | yes | yes | no | 53.9 | 1.7% |
| Lekha | hi-IN (Hinglish script) | female | 1 | yes | **no** | quote, story | yes | yes | **no** | yes | no | 54.6 | 60.8% |

```json
{
  "voices": 2,
  "english_script_voices": 1,
  "decisions_identical_across_english_voices": {
    "audible_question_kept_and_boosted": true,
    "inaudible_question_removed": true,
    "inaudible_question_marked": true,
    "reel_types": true,
    "story_reel_has_story": true,
    "quote_found": true,
    "fact_found": true,
    "recap_has_topic": true,
    "recap_has_definition": true,
    "students_in_reels_or_recap": true
  },
  "all_decisions_identical": true,
  "fillers_removed_range": [
    1,
    7
  ],
  "scripted_fillers": 8,
  "recap_seconds_range": [
    53.9,
    54.6
  ],
  "mean_wer_by_gender": {
    "male": 0.017,
    "female": 0.608
  },
  "mean_wer_by_accent": {
    "en-IN": 0.017,
    "hi-IN (Hinglish script)": 0.608
  }
}
```
