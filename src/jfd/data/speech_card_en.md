# JOSIE-Live Japanese Speech (unofficial)

[日本語](README_ja.md)

Japanese two-channel **synthetic speech** for full-duplex dialogue research: backchannels, barge-ins, quiet requests
and tool-call waits, with Japanese word timings. It is an unofficial derivative of
[JOSIE-Live-0-Duplex-422H](<SRC>) by **JOSIE Labs**, built from the machine translation in
[JOSIE-Live Japanese Text](https://huggingface.co/datasets/<TEXT>). Not affiliated with or endorsed by JOSIE Labs.

- <N> conversations, <H> hours (train <TRAIN> / validation <VAL> / test <TEST>; same split as the text version)
- <TURNS> turns, <BC> backchannels, <BI> barge-ins
- 24 kHz, 16-bit, stereo FLAC. **Left (0): assistant. Right (1): user.**
- One assistant voice and <VOICES> user voices

## How it was made
Each turn was synthesised as a whole from the Japanese text (split only where it has a silence longer than 1.5 s) and
placed on a new timeline.

- Gaps between turns and barge-in overlaps keep the durations of the English original. The Japanese audio is about 1.4
  times as long.
- Long silences inside a turn (tool-call waits, quiet periods) are kept. Backchannels start 0.05-0.3 s after the word
  they follow.
- All voices were generated from written descriptions. No real speaker was used as a reference.
- Two speech recognisers checked every unit, and units that failed were synthesised again, up to 4 times in total.

Models:

<MODELS>

## Fields
| Field | Content |
|---|---|
| `audio`, `duration_sec` | The conversation |
| `turns[].start_sec`, `end_sec`, `words` | Times in the **Japanese** audio, in seconds |
| `turns[].was_cut` | The turn was cut off by a barge-in |
| `events[]` | `backchannel` and `barge_in` have times. For a barge-in they span the overlap. `tool_call`, `quiet` and `small_talk` only link to turns (`anchor_turn_id`, `related_turn_ids`) |
| `quality_flags` | Flags from the speech step (below) |
| `text_quality_flags` | Flags from the translation step; see the text version |
| `voice_user`, `source_voice_user` | The Japanese voice, and the voice name in the original |

| Flag | Meaning | Count |
|---|---|---|
| `reading_needs_review` | The transcription still did not match the text after 4 tries | <READ> |
| `voice_needs_review` | The voice still differed from its reference after 4 tries | <VOICE> |
| `pause_estimated` | The position of a long silence was estimated from sentence lengths | <PAUSE> |

## Access
The page is public, but downloading requires an access request that is approved manually. Log in with `hf auth login`
after approval.

## Usage
<USAGE>

To write one FLAC and one `<id>.json` per conversation, in the layout of the original:

<EXPORT>

## Limitations
- **This is synthetic speech.** It carries an inaudible watermark (silentcipher) added by the Irodori-TTS runtime. In a
  sample it was detected in most segments, but not in every one.
- The source of the training audio of the speech synthesis models has not been published.
- All checks were automatic. No human listened to the whole dataset, and word timings (forced alignment) were not
  compared with human labels. English words inside Japanese text were checked only for length.
- The text is machine-translated and contains some errors. The original records `anthropic/claude-haiku-5-5` as the
  generator of the conversations. Facts stated in them are not verified.
- The speech is read from text, so laughter, hesitation and other spontaneous behaviour are mostly missing.

## License
[CC BY 4.0](<CC>). Credit JOSIE Labs for the original and indicate that this is a modified version (translated into
Japanese and re-synthesised).
