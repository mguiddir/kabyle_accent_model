# Kabyle Accent Module

Goal: improve Kabyle (Taqbaylit) pronunciation with a rule-based G2P prototype and a future speech model trained only on audio and transcripts that the project has permission to use.

## Why this exists

Gemini can *speak* Kabyle, but there is no Kabyle pronunciation/accent module, so it reads Kabyle text with a foreign accent. Kabyle orthography (Berber Latin alphabet) does not map cleanly to the phoneme set Gemini expects. This project builds:

1. A **Kabyle grapheme-to-phoneme (G2P)** model that turns Kabyle text into IPA phonemes.
2. An **accent module** that emits SSML `<phoneme>` tags so Gemini (or any SSML TTS) pronounces Kabyle correctly.
3. A carefully aligned speech dataset (the training signal) for later TTS fine-tuning.

## Portability and GPU check

The existing `scripts/setup.sh` is macOS-specific; do not use it on Windows. The
GPU preflight script uses the Python standard library and optionally checks
PyTorch, so it can identify Windows video adapters even before the project
dependencies are installed.

On the Dell, unzip the code-only transfer bundle, open PowerShell in its folder,
and run:

```powershell
.\.venv-1\Scripts\python.exe scripts\check_gpu.py
```

The original `.venv` referred to a Python install under another Windows user.
Its interpreter path has been repaired for the installed Python 3.10.11, but
that environment has CPU-only PyTorch. The existing `.venv-1` has CUDA-enabled
PyTorch 2.5.1 and detects the laptop's MX130; use it for GPU checks. The MX130
has only 2 GiB of VRAM, so it is suitable for preparation and some inference,
not F5-TTS fine-tuning. GPU availability does not guarantee that a training
recipe will fit or work.
This bundle is for hardware inspection only: the current `train_tts.py` path
targets XTTS v2, which does not support Kabyle, so do not start `make train`
from this copy.

The transfer bundle intentionally excludes Common Voice audio and metadata,
prepared subsets, personal recordings, model weights, and generated outputs.
The prepared Common Voice subsets remain local; do not copy them to another
device or cloud runtime without permission from Mozilla.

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

Forvo's [terms of use](https://fr.forvo.com/terms-and-conditions/) limit free use
of its pronunciation service to personal/academic, non-commercial purposes and
restrict substantial database extraction. Do not scrape or use Forvo recordings
to train or distribute this model without an explicit license covering that use.

Glosbe's [Common Voice kab source record](https://app.glosbe.com/source/166701)
declares CC BY-SA 3.0, which permits reuse and adaptation with attribution and
ShareAlike. The `azul fell-ak` audio metadata points to Common Voice clip files
and hashed contributor IDs, so the source-level license alone does not confirm
the rights for every original recording. The [Common Voice 27.0 Kabyle data
card](https://mozilladatacollective.com/datasets/cmu5xcvp800eao107zfex7alc)
declares CC0 but forbids identifying speakers and re-hosting or sharing the
dataset. Do not use contributor hashes to identify or aggregate a person's
recordings for voice cloning. Until clip-level rights and intended use are
confirmed, do not train or redistribute models from Glosbe-hosted copies; share
links to the source and dataset card instead of the audio files.

Berberosphere's [French–Kabyle translator article](https://berberosphere.org/blogs/culture-kabyle/traducteur-francais-kabyle-gratuit)
and [vocal-tools article](https://berberosphere.org/blogs/culture-kabyle/traduction-kabyle-francais-vocal)
are guides to third-party services, not a pronunciation corpus; neither provides
Kabyle audio samples. No open reuse license was found for the articles. The
linked [Freelang dictionary terms](https://www.freelang.com/enligne/dic-cgu.php)
state that its word lists remain their authors' property and are not public
domain. Do not copy those lists; also treat the blog's "Az + Ul" explanation of
*azul* as an unverified folk etymology, not a pronunciation or grammar rule.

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
- The laptop's MX130 has 2 GiB of VRAM. It can prepare the dataset, but it is
  not suitable for F5-TTS fine-tuning.
- **You need timed Kabyle transcripts and permission to use the recording.**
  Untimed lyrics alone are insufficient to make trustworthy TTS examples.
  Whisper transcription of Kabyle is weak and is not accepted as a training
  alignment fallback.

### Start with Mozilla Common Voice Kabyle

The [Mozilla Data Collective Common Voice 27.0 Kabyle release](https://mozilladatacollective.com/datasets/cmu5xcvp800eao107zfex7alc)
declares CC0-1.0 for validated recordings from many Kabyle speakers, but its
data card also prohibits identifying speakers and re-hosting or sharing the
dataset. Keep preparation local; get written clarification from Mozilla before
copying any portion to a third-party cloud runtime. The 18.7 GB archive is not
mirrored by this project. To download it to the
removable drive containing this checkout, run this from the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download_common_voice.ps1
```

The script prompts for the Mozilla API key with hidden input, requests a
presigned download URL, and saves the archive under `data\downloads\`. It
requires at least 20 GB free for the archive; extraction and converted WAVs need
additional space. Check available drive capacity before preparing the subset.
The archive and any partial download are ignored by Git. If a transfer is
interrupted, rerun the script to request a fresh URL and resume the partial
file. Do not paste API keys into chat or command arguments.

After the archive finishes downloading, prepare a bounded 20-hour sample in a
separate output directory for the F5 path. The Python requirements include a
bundled FFmpeg executable for MP3-to-WAV conversion:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train.prepare_common_voice --archive "data\downloads\common-voice-scripted-speech-27-0-kabyle-7c23583c.tar.gz" --out data\train\cv27_f5 --hours 20
```

For a female-only subset, use Common Voice's self-declared gender field (no
speaker identification) and keep it separate from the all-speaker sample:

```powershell
.\.venv\Scripts\python.exe -m src.train.prepare_common_voice --archive "data\downloads\common-voice-scripted-speech-27-0-kabyle-7c23583c.tar.gz" --out data\train\cv27_f5_female --hours 20 --gender female
```

To audition the prepared female-labeled clips, run
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts\serve_female_audition.ps1`
and open `http://127.0.0.1:8765/outputs/female_voice_audition.html`. The page
must be served over localhost; browsers may block WAV playback from a `file://`
page.

The script extracts the archive under `data/common_voice/`, filters audio to
2–12 seconds, converts clips to 24 kHz mono WAV, and writes speaker-disjoint
train/dev/test metadata under the selected output directory. Only clips
included in the chosen subset are converted. Use the validated split metadata,
review the output before training, and do not attempt to identify speakers or
re-host/share the source dataset. The dataset card specifies those restrictions.

### F5-TTS fine-tuning (cloud only, permission required)

The F5-TTS community corpus already downloaded for this project combines
Common Voice with Tatoeba and has unresolved per-row licensing. Do not train on
that mixed corpus. The pipeline below uses only the locally prepared Common
Voice 27 subset and checks every transcript character against F5's pretrained
vocabulary before preprocessing. It emits F5's required `audio_file|text`
manifest and delegates Arrow preparation and fine-tuning to the official
[F5-TTS training code](https://github.com/SWivid/F5-TTS).

**Do not upload the Common Voice files to Colab or Kaggle yet.** The current
Mozilla data card's no-rehosting/sharing restriction needs written clarification
for third-party cloud training. The script does not upload data; only run it on
a cloud GPU after this use is authorized. Free notebook runtimes are ephemeral;
copy checkpoints from `F5-TTS/ckpts/kabyle/` to persistent storage before
disconnecting, and restore that directory to resume.

Once authorized, copy the prepared `cv27_f5` folder to the cloud runtime and
install the official F5-TTS repository there:

```bash
git clone https://github.com/SWivid/F5-TTS.git /content/F5-TTS
python -m pip install -e /content/F5-TTS
```

Make this project code available in the runtime as well, then prepare the
dataset and print the training command:

```bash
python -m src.train.run_f5_finetune \
  --dataset-root /content/cv27_f5 \
  --f5-repo /content/F5-TTS
```

That command validates 24 kHz mono audio and tokenizer coverage, then creates
the F5 Arrow dataset. To launch training, add `--train`. The launcher refuses
to start below 14 GiB visible VRAM; upstream recommends a 16 GB GPU. It uses
conservative batches, saves checkpoints every 500 updates, and leaves Weights &
Biases logging disabled, so no tracking API key is needed. The public [F5 base
weights](https://huggingface.co/SWivid/F5-TTS) are licensed CC BY-NC; resulting
models must be treated as noncommercial.

Free GPU access is not guaranteed. [Google Colab](https://research.google.com/colaboratory/faq.html)
requires a Google account but no API key for its notebook UI; GPU availability
and usage limits vary, and sessions can disconnect. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
requires a Kaggle account; its GPU quota changes, so check the notebook
settings/account quota before starting. Neither notebook UI requires an API
token; Kaggle's token is only needed for programmatic CLI/API operations.
The practical split is local dataset preparation, one-provider cloud training,
then local inference. Training one job jointly across this laptop and a cloud
GPU is not supported by this pipeline.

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

### Kabyle phonetic inventory

The G2P includes the emphatic consonants and affricate graphemes described in
[Izemrane's Kabyle phonetics chart (URNOP, 2016)](https://urnop-alger2.com/wp-content/uploads/2019/03/phonetique_kabyle_tab2016.pdf).
The chart also describes spirantization and labio-velarization as context-sensitive
or variable pronunciations. The default transliteration therefore keeps the
underlying consonants and gemination instead of applying those variants blindly.

### Language and grammar notes

The CRB's [phonology](https://www.centrederechercheberbere.fr/phonologie.html),
[notation](https://www.centrederechercheberbere.fr/notation.html), and
[Kabyle transcription](https://www.centrederechercheberbere.fr/transcription-kabyle.html)
pages support keeping standard spellings distinct from local surface
pronunciations. In particular, spirantization and labio-velarization vary by
dialect and context, so broad letter substitutions would be unsafe. Its
pan-Berber overview describes a basic /i, a, u/ vowel system and a fortis/lenis
consonant contrast; the exact Kabyle realization should be checked against
Kabyle-specific evidence rather than inferred from that overview.

The CRB's [verb](https://www.centrederechercheberbere.fr/verbe.html) page
describes aorist, intensive aorist, and preterite themes, with preverbs adding
aspectual, modal, or temporal meaning. Its [syntax](https://www.centrederechercheberbere.fr/syntaxe.html)
page treats the verb and its person marking as central to many clauses, while
also noting topic-fronted and nominal constructions. The [lexicon](https://www.centrederechercheberbere.fr/lexique.html)
and [derivation](https://www.centrederechercheberbere.fr/derivation.html)
pages describe consonantal roots and derivational patterns, but caution that
lexicalization and borrowing make many words opaque synchronically. These are
grammar references, not direct G2P rules; no new model rules were inferred
from them.

The [Centre de Recherche Berbère transcription table](https://www.centrederechercheberbere.fr/transcription-kabyle.html)
provides word-level MP3 examples, but its footer claims © CRB 2011 and its legal
notice states no open reuse license. Use it for reference listening only; do not
add its recordings to training data without permission. The [Scribd PDF
"Alphabet et phonétique kabyle"](https://www.scribd.com/document/638596160/Untitled)
is listed as six pages, but the public page exposes no document text or open
reuse license. It has not been used to change G2P rules or train the model.
The [Ayamun-hosted Dallet French–Kabyle dictionary](http://www.ayamun.com/DALLET-F-K.pdf)
is a 278-page scan, not an openly licensed dataset. [Ayamun's site](http://www.ayamun.com/)
says reproduction requires editorial approval; this is not blanket permission to
extract entries or train on the book. No dictionary text has been ingested.
The [Asadlis-hosted *Amawal n Teqbaylit d Tumẓabt*](https://www.asadlis-amazigh.com/fr/wp-content/uploads/livres/Vocabulaire%20Kabyle%20Mozabite.pdf),
by Abdellah Nouh and published by HCA (2006/2007), is a glossary comparing
vocabulary shared by Kabyle and Mozabite. No open reuse license is stated on
the document or hosting site, so treat it as a manual reference only; no entries
have been extracted.
The [Tadjenanet French–Kabyle dictionary](http://tadjenanet.free.fr/kabylie/dictionnaire.htm)
is text-only; no pronunciation audio was found. The site's footer says © 2002–2008
and “Tous droits réservés,” with no open reuse license. Its legacy spellings
include characters such as `$`, `ê`, and `î`, and some entries have duplicate
variants; use only for cautious manual lookup, not bulk extraction or training.

The [1878 *Dictionnaire français-kabyle* by Augustine Olivier](https://archive.org/details/dictionnairefran00oliv)
is a historical public-domain-era source (the Archive record dates it to 1878,
lists Olivier as 1836–1889, and notes no copyright page). Its preface says its
French-letter notation is approximate and describes a regional variety around
the Djurdjura/Fort-National area. It includes phonetic clues such as `th` being
like English *th*, `kh` approximating Spanish *j*, and variable weakening of
some consonants. These conventions are not one-to-one with modern Kabyle IPA;
the OCR is noisy and should be checked against the scan. The book has no audio,
and no wholesale OCR lexicon has been imported.

The user-provided 66-page scan of *Si Mohand Isefra* is a 1994 edition, not a
19th-century printing. Its front matter reserves rights to the translation,
preface, and annexes; permission for the Kabyle poem text was confirmed by the
user. An uncorrected OCR draft is stored at
`data/learn/si_mohand_isefra_kabyle_ocr_draft.txt`. It contains only the
left-hand Kabyle pages; the facing French translation was excluded. OCR may
still contain errors or editorial notes, so do not use it for training until a
Kabyle speaker reviews it. The linked YouTube performance is a separate
recording and has not been used.

### Hugging Face Kabyle leads reviewed

The [TTS4ALL/Kabyle_TTS dataset](https://huggingface.co/datasets/TTS4ALL/Kabyle_TTS)
lists 5,318 audio/text rows (one speaker, 0.71-4.46 seconds per clip; about
1.08 GB to download), but its card provides only a schema and no license or
recording provenance. Do not use it for training until both the recordings'
rights and their origin are confirmed.

The [TutlaytAI/kabyle_asr dataset](https://huggingface.co/datasets/TutlaytAI/kabyle_asr)
lists 32,813 training and 14,064 test audio/text rows. Although the dataset card
uses the generic `cc` label, sampled rows contain both CC BY 4.0 and CC BY-NC
4.0 values, and the card does not explain the underlying recording sources.
This is an ASR corpus, not TTS training data; do not treat the whole dataset as
cleared or combine its records without checking each item's license and origin.

The [azrunguraya Kabyle audio dataset](https://huggingface.co/datasets/azrunguraya/kabyle-audio-taqbaylit-language)
has an Apache-2.0 tag, but its README only states that license, its files have
no accompanying transcripts, and their recording provenance is not described.
The [ad019el audio/text dataset](https://huggingface.co/datasets/ad019el/dataset_kabyle)
has 2,000 rows but its card says “More Information needed” and gives no license.
Neither is ready to add to the training pipeline.

The [Sifal Kabyle–French dataset](https://huggingface.co/datasets/Sifal/Kabyle-French)
contains about 115,000 text pairs identified as Tatoeba exports. Its card uses
the generic `cc` label and warns that the pairs are unverified. It may be a
future text-validation lead, not pronunciation/audio training data or a trusted
lexicon as-is.

The [Tamazight-NLP text-datasets collection](https://huggingface.co/collections/Tamazight-NLP/text-datasets)
includes three Kabyle paragraph corpora from the Imsidag community:
[UMMTO](https://huggingface.co/datasets/Imsidag-community/kabyle-corpus-ummto)
(690,917 rows), [Bouira](https://huggingface.co/datasets/Imsidag-community/kabyle-corpus-ubouira)
(336,982 rows), and [HCA](https://huggingface.co/datasets/Imsidag-community/kabyle-corpus-hca)
(188,620 rows). Their cards declare CC BY-SA 4.0 and identify institutional
repositories as sources. The collection maintainer says some corpora are
intentionally unclean for building language tools; the HCA corpus is also
described as semi-cleaned. These are text-only candidates for orthography and
lexical analysis, not TTS training data. The cards do not provide rights for
each source document, so verify the source licenses before ingesting or training
on the corpus; if cleared, preserve attribution and ShareAlike obligations.
The [kabyle-raw-text dataset](https://huggingface.co/datasets/Imsidag-community/kabyle-raw-text)
has only a generic `cc` label and insufficient provenance, so do not use it as
is.

The [Taqbaylit PDF collection](https://huggingface.co/datasets/taqbaylit/adlis-pdfs)
has an MIT repository tag but contains hundreds of separate, mostly modern
books; that tag does not establish reuse rights for every book in the collection.
Do not bulk-download or OCR it as a licensed corpus. The
[Amazigh Lyrics Collection](https://huggingface.co/datasets/abdelhaqueidali/Amazigh-Lyrics-Collection)
is WIP, mostly Moroccan lyrics, and says the underlying lyrics remain their
authors' copyright; its `other` license is not clearance for training.
`collectivat/amazic` declares CC BY 2.0 but focuses on Moroccan Tamazight and
other languages, not Kabyle speech. These sources have not been ingested.

### Additional Kabyle speech and model leads

The [CMU Wilderness Kabyle page](http://festvox.org/cmu_wilderness/KABCEB/index.html)
reports 4,426 aligned utterances totaling about 7 hours 45 minutes and shows
TTS examples. The [Wilderness project overview](http://festvox.org/cmu_wilderness/)
says its material is based on New Testament readings from Bible.is. This may be
useful for alignment research or a future baseline, but the page does not
establish reuse rights for the Bible text or recordings. Do not download or use
it for training until those rights are verified.

The [NVIDIA Kabyle Conformer-Transducer checkpoint](https://huggingface.co/nvidia/stt_kab_conformer_transducer_large)
is an ASR model, not TTS. Its model card reports training on about 131 hours of
Mozilla Common Voice 10.0 Kabyle speech, lists CC BY 4.0 for the checkpoint,
and reports 18.86% test WER on that release. It accepts 16 kHz mono audio and
could be evaluated as an ASR baseline or transcript-QA aid for a later Common
Voice workflow; it does not provide new speech data or a Kabyle TTS voice.
The [AIBase listing](https://model.aibase.com/models/details/1962398921670266880)
points to this NVIDIA model; prefer the model card for technical and license
details. The checkpoint has not been downloaded or tested locally.

The [F5-TTS Kabyle dataset](https://huggingface.co/datasets/taqbaylit/f5tts-kabyle-dataset)
(the provided `boffire` link redirects here) claims 59,462 clips / 41.3 hours
at 24 kHz. It combines Tatoeba audio and Common Voice 26.0. The aggregate card
labels the Common Voice portion "Mixed", while its linked Common Voice subset
declares CC0-1.0; the aggregate metadata has no per-row license or speaker ID.
The Tatoeba source card says to follow original per-item license/attribution.
Resolve that source-level mismatch and audit records before using the combined
corpus. The published F5-TTS recipe is a separate training stack and recommends
a 16 GB GPU, beyond this laptop's 2 GB MX130.

The [Tamazight Open Speech Dataset](https://mozilladatacollective.com/datasets/cmok1w0j002jcmr075bsof72y)
is listed as Apache-2.0 and contains 1,801 recordings (about 459 MB), but its
card describes Standard Moroccan Amazigh with Tifinagh transcripts and the
creator's own voice. Kabyle is not established as the variety, so do not treat
it as Kabyle TTS training data.

The [Tutlait v1 dataset](https://huggingface.co/datasets/Ma-OpenHub/Tutlait-v1),
described in the [2026 paper](https://arxiv.org/html/2609.38219), declares
CC BY 4.0 and contains about 20.9 hours across several varieties. Its Kabyle
subset is only 28 clips (about 72 seconds, four speakers), and its text field
is Arabic translation rather than Kabyle transcription. It is not a usable
Kabyle text/audio TTS or ASR corpus; treat it as a possible speech-translation
research lead only. The dataset card also notes that Tatoeba sentences retain
their separate CC BY 2.0 FR terms.

The [FLORES-200-Kabyle dataset page](https://huggingface.co/datasets/Tamazight-NLP/FLORES-200-Kabyle)
returned HTTP 401 to anonymous retrieval, so its contents, access conditions,
and license could not be verified. No data has been downloaded or used.

The [TrustAm Tamazight page](https://www.trustamai.com/data/languages/tamazight)
describes custom speech collection on request, not an openly downloadable
Kabyle corpus. Its page uses Tamazight/Berber as an umbrella covering several
distinct varieties, including Kabyle; other varieties' audio should not be
treated as Kabyle training data without verification. The
[Cognegica Kabyle page](https://www.cognegicanetworks.com/datasets/language/kabyle/)
currently says there are no off-the-shelf Kabyle datasets in its catalog and
offers custom collection. These are potential vendor leads, not available
project data; their rights and quality claims have not been independently
verified.

The hosted [OmniVoice Kabyle Space](https://huggingface.co/spaces/boffire/OmniVoice-kabyle)
selects Kabyle (`kab`) on the [OmniVoice model](https://huggingface.co/k2-fsa/OmniVoice),
which advertises multilingual zero-shot TTS. The model card licenses its weights
CC BY-NC because of training-data constraints; its 0.6B parameters make it a
possible comparison candidate, not an automatically cleared replacement or
fine-tune for this project. The Space runs on an A10G and includes a reference
voice asset whose recording provenance is not stated; do not reuse that asset
or use the Space for voice cloning. Its other option, [Higgs Audio v3](https://huggingface.co/multimodalart/higgs-audio-v3-tts-4b-transformers),
is a 4B-parameter research/non-commercial model and is not suitable for this
laptop's 2 GB MX130.

A non-cloning smoke test with the generic phrase `Azul fell-ak, tanemmirt.`
completed through the OmniVoice Space (1.69 s audio, Space reported CPU
inference); the local MMS script generated the same phrase on the MX130 (1.70 s).
The WAVs are in the ignored `outputs/` directory as
`azul_omnivoice_comparison.wav` and `azul_mms_comparison.wav`. This checks that
both paths generate audio, not which pronunciation is correct; Kabyle speakers
must review the samples. OmniVoice was not installed locally: its package
requires Transformers 5.3+, while this project uses the 4.x API for MMS.

The [Kabyle TTS API Space](https://huggingface.co/spaces/RaptorMetal97/kabyle-tts-api)
wraps the existing `facebook/mms-tts-kab` checkpoint rather than providing a
new model or dataset. Its Apache-2.0 Space license does not change the model's
own license. The app applies unvalidated spelling substitutions before
synthesis; do not copy those rules into G2P without native-speaker review and
pronunciation tests.

The older [Amazigh-TTS Space](https://huggingface.co/spaces/ayymen/Amazigh-tts)
also selects `kab` through the existing MMS TTS library; it is a wrapper, not a
new Kabyle checkpoint. Its Space-level CC BY 4.0 tag does not replace the MMS
checkpoint's CC BY-NC 4.0 terms. The
[ONNX Kabyle TTS example](https://github.com/athmanemokraoui/kabyle-tts)
likewise wraps the same MMS checkpoint. Its proposed `p`/`v`/`o` character
substitutions are not validated Kabyle normalization rules and should not be
copied into this project's G2P.

The [Phoonnx Miro Kabyle voice](https://huggingface.co/Phoonnx/phoonnx_kab-DZ_miro_o2i)
is a single-speaker, voice-converted MMS-adjacent model licensed CC BY-NC-ND
4.0, which prohibits building derivatives. Its dataset card says the upstream
source audio has no declared license. Do not use this model or its derived
dataset for fine-tuning.

### Kabyle baseline voice (noncommercial)

Meta publishes a Kabyle VITS checkpoint at
[facebook/mms-tts-kab](https://huggingface.co/facebook/mms-tts-kab). It speaks
Kabyle but does not clone your voice. Its **CC BY-NC 4.0** license limits use
to noncommercial purposes. The model uses its own speaker voice; your recordings
are not sent anywhere.

Install a CUDA-enabled PyTorch build that matches your driver using the
[PyTorch installation selector](https://pytorch.org/get-started/locally/), then
install Transformers 4.x and generate a local baseline:

```bash
python -m pip install "transformers>=4.40,<5"
python -m src.g2p.mms_synthesize "Azul fell-iw, tanemmirt" --out outputs/mms_kabyle.wav
```

This is GPU-accelerated synthesis, not fine-tuning. The Hugging Face VITS
implementation currently does not support training; XTTS fine-tuning is also
not a viable option on a 2 GB MX130. Keep `make train` for a supported training
GPU rather than trying to fit XTTS into this laptop's VRAM.

The accent module is model-agnostic: it converts Kabyle text to IPA and wraps it in
`<phoneme alphabet="ipa">` SSML, so any SSML-capable voice (Gemini TTS, etc.) speaks
Kabyle with the right phonemes instead of a foreign accent. Correctness improves as you
collect songs (`make discover download lyrics`) and refine the lexicon/overrides.

## Status

Stage 1 (collection + G2P + **SSML accent proxy** + Gemini TTS wrapper) is implemented
and runnable after setup. Stage 2 (TTS fine-tune) remains a stub in `src/train/`.