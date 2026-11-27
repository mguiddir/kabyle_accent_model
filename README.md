# Kabyle Accent Module

Goal: improve Kabyle (Taqbaylit) pronunciation with a rule-based G2P prototype and a future speech model trained only on audio and transcripts that the project has permission to use.

## Why this exists

Gemini can *speak* Kabyle, but there is no Kabyle pronunciation/accent module, so it reads Kabyle text with a foreign accent. Kabyle orthography (Berber Latin alphabet) does not map cleanly to the phoneme set Gemini expects. This project builds:

1. A **Kabyle grapheme-to-phoneme (G2P)** model that turns Kabyle text into IPA phonemes.
2. An **accent module** that emits SSML `<phoneme>` tags so Gemini (or any SSML TTS) pronounces Kabyle correctly.
3. A carefully aligned speech dataset (the training signal) for later TTS fine-tuning.

## Environment status (READ FIRST)

The toolchain is now installed and verified on this machine (no sudo / no Homebrew needed):

- Xcode Command Line Tools: installed (`git`, `python3` 3.9.6 work).
- Python deps: installed in `.venv` (yt-dlp, faster-whisper, librosa, google-genai, webrtcvad, ...).
- ffmpeg: static binary at `./bin/ffmpeg` (added to PATH by the Makefile).

To reproduce on a fresh machine (Homebrew is **not** required):

```bash
xcode-select --install          # if not already installed (GUI dialog)
bash scripts/setup.sh           # venv + pip deps + static ffmpeg into ./bin
source .venv/bin/activate
```

If you prefer Homebrew and have sudo: `brew install python ffmpeg yt-dlp` also works;
`scripts/setup.sh` uses the no-sudo path by default.

## Pipeline

```
 YouTube search ──► manifest.jsonl ──► audio (16k wav) ──┐
 (yt-dlp)          (metadata)                            │
                                                         ├──► preprocess (VAD/trim)
 Lyrics (paroles) ──► lyrics/<id>.txt ───────────────────┤
                                                         │
                                                         ▼
                              forced alignment (bootstrap ASR)
                                                         │
                                                         ▼
                       Kabyle G2P  ──►  SSML accent module  ──►  Gemini TTS
                             ▲
                             └── trained/refined on the aligned song data
```

Stage-by-stage (see `Makefile`):

| Stage | Command | Output |
|------|---------|--------|
| Discover | `make discover` | `data/manifests/manifest.jsonl` |
| Download | `make download` | `data/audio/*.wav` |
| Lyrics | `make lyrics` | `data/lyrics/*.txt` |
| Preprocess | `make preprocess` | `data/segments/*.wav` |
| Align | `make align` | `data/align/*.json` |
| G2P demo | `make g2p` | prints IPA + SSML |
| Train (later) | `make train` | `models/` |

## Layout

```
src/collect/      YouTube discovery, audio download, lyrics acquisition
src/preprocess/   VAD, silence trim, normalization, segmentation
src/align/        forced-alignment bootstrap (faster-whisper -> MFA)
src/g2p/          Kabyle G2P (rules + learned) and SSML accent module
src/train/        TTS fine-tuning (VITS/XTTS) - stage 2
config.yaml       keywords, artists, paths, audio params
data/             audio, lyrics, manifests, segments, align (gitignored)
models/           trained checkpoints (gitignored)
outputs/          generated audio / eval (gitignored)
```

## Data sources & artists (seeds in `config.yaml`)

Classic/modern Kabyle artists whose songs have clear vocals and available paroles:
Idir, Lounis Aït Menguellet, Takfarinas, Djurdjura (Djur Djou), Ferhat Mehenni,
Kamel Hamiche, Nadia Yacine, Celia Ouahchi, Amirouche, etc. Search keywords also
include `paroles`, `lyrics`, `Kabyle`, `Taqbaylit`, `village kabyle`.

## Legal / ethical note

Songs, recordings, and lyrics may be copyrighted. Do not scrape or use the lyrics at
Lyricstranslate (or recordings linked there) for model training unless you have the
necessary permission or license. Research intent alone does not grant those rights.
Use public-domain or appropriately licensed recordings/transcripts, obtain consent,
and comply with each source's terms. Do not redistribute material you do not own.

## Learn pronunciation from a song list (teacher model)

Give it authorized Kabyle transcripts or videos with Kabyle subtitles. It converts
the text to IPA with a teacher model (Gemini or Ollama), aggregates `word -> IPA`
votes into `data/learn/learned_lexicon.tsv`, then removes temporary subtitle files.
This is text-based lexicon induction, not acoustic learning: the teacher does not
listen to the song. Audio/text training examples are built separately below.

```bash
export GEMINI_API_KEY=...        # never hardcode/commit
# data/songs.jsonl: one per line, either a URL or {"url": "...", "lyrics": "..."}
make learn SONGS=data/songs.jsonl
# small test run:
make learn SONGS=data/songs.example.jsonl
```

Notes:
- `learn.backend` must be `ollama` (local) or `gemini` (cloud). The `rules` backend
  only repeats the existing G2P rules and cannot learn; `make learn` rejects it
  instead of writing a misleading lexicon.
- **Ollama (better local IPA, still free):** install from ollama.com, `ollama pull llama3.1`,
  set `learn.backend: ollama`. No key, runs on your machine.
- Text source order: provided `lyrics` > Kabyle (`kab`) video subtitles. Descriptions,
  French subtitles, and Whisper guesses are excluded to avoid polluting the lexicon.
- The learned lexicon is reused offline; the G2P loads it automatically.

## Fine-tune a Kabyle TTS (the real accent fix)

The SSML/IPA accent proxy only helps with phoneme-capable engines; for a genuinely
good Kabyle accent, fine-tune a neural TTS (Coqui **XTTS v2**) on Kabyle speech.

```bash
# 1. Build a parallel corpus from permitted recordings with timed Kabyle text
make dataset SONGS=data/songs.jsonl        # -> data/train/metadata.csv + wavs/
# 2. Fine-tune (needs a GPU; dry-run by default)
make train                                  # prints the command; add --run on a GPU box
```

Each JSONL item must contain either timed Kabyle `segments`, or point to a video
with Kabyle subtitle cues. Plain lyrics (including text from a lyrics website),
video descriptions, French translation subtitles, and ASR guesses are not assigned
to audio by dividing the text across arbitrary clips. This earlier heuristic made
false training pairs and could degrade the voice. Example (times are seconds):

```json
{"url":"https://example.org/permitted-kabyle-recording","segments":[{"start":1.2,"end":2.5,"text":"Azul fell-iw"},{"start":2.5,"end":4.0,"text":"Tanemmirt"}]}
```

For videos, the builder requests Kabyle subtitle tracks and preserves their cue
timestamps. Review the resulting metadata and listen to samples before training;
captions can still be mistranscribed or poorly timed. A run with no timed text
produces no training clips.

**Requirements / reality:**
- Fine-tuning a neural TTS is **not practical on this Mac (no GPU)** — run it on a
  GPU machine or Google Colab (`pip install -r requirements-train.txt`).
- **You need timed Kabyle transcripts and permission to use the recording.**
  Untimed lyrics alone are insufficient to make trustworthy TTS examples.
  Whisper transcription of Kabyle is weak and is not accepted as a training
  alignment fallback.

## Usage (accent proxy - the chosen deliverable)

```bash
# text -> SSML with IPA phonemes (feed this to Gemini/any SSML TTS)
make accent TEXT="Azul fell-iw, tanemmirt"
echo "Taqbaylit" | python3 -m src.g2p.proxy

# synthesize through Gemini TTS (needs: pip install google-genai, GEMINI_API_KEY)
make gemini TEXT="Azul fell-iw"

# improve pronunciation from collected lyrics, then correct overrides
make refine
# edit data/g2p_overrides.tsv  (word<TAB>ipa), it is applied automatically
```

The accent module is model-agnostic: it converts Kabyle text to IPA and wraps it in
`<phoneme alphabet="ipa">` SSML, so any SSML-capable voice (Gemini TTS, etc.) speaks
Kabyle with the right phonemes instead of a foreign accent. Correctness improves as you
collect songs (`make discover download lyrics`) and refine the lexicon/overrides.

## Status

Stage 1 (collection + G2P + **SSML accent proxy** + Gemini TTS wrapper) is implemented
and runnable after setup. Stage 2 (TTS fine-tune) remains a stub in `src/train/`.