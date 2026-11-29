.PHONY: help setup discover download lyrics preprocess align g2p refine accent gemini speak voice mms learn dataset commonvoice train test clean

export PATH := $(CURDIR)/bin:$(PATH)

help:
	@echo "setup      install system + python deps (run xcode-select --install first)"
	@echo "discover   search YouTube -> data/manifests/manifest.jsonl"
	@echo "download   download audio -> data/audio/*.wav"
	@echo "lyrics     fetch paroles -> data/lyrics/*.txt"
	@echo "preprocess VAD/trim/segment -> data/segments/*.wav"
	@echo "align      forced-align segments -> data/align/*.json"
	@echo "refine     build reviewable lexicon from lyrics -> data/manifests/lexicon.tsv"
	@echo "speak      speak a Kabyle phrase (TEXT=\"...\") -> outputs/speak.wav"
	@echo "voice      clone your voice (TEXT=\"...\" SPEAKER=... OUT=...)"
	@echo "mms        speak Kabyle with Meta MMS VITS (noncommercial model)"
	@echo "learn      learn word->IPA from a song list (SONGS=data/songs.jsonl)"
	@echo "dataset    build TTS corpus from songs -> data/train/metadata.csv"
	@echo "commonvoice prepare a bounded Kabyle subset from an official CV archive"
	@echo "train      fine-tune Kabyle TTS (needs GPU; dry-run by default)"
	@echo "g2p        demo Kabyle G2P + SSML accent module"
	@echo "accent     text -> SSML(IPA) accent proxy (TEXT=\"...\" make accent)"
	@echo "gemini     synthesize via Gemini TTS through accent module (TEXT=\"...\")"
	@echo "test       run unit tests"
	@echo "clean      remove generated data/models/outputs"

setup:
	bash scripts/setup.sh

discover:
	python3 -m src.collect.discover --config config.yaml

download:
	python3 -m src.collect.download --config config.yaml

lyrics:
	python3 -m src.collect.lyrics --config config.yaml

preprocess:
	python3 -m src.preprocess.audio --config config.yaml

align:
	python3 -m src.align.forced_align --config config.yaml

g2p:
	python3 -m src.g2p.kabyle_g2p --demo

refine:
	python3 -m src.g2p.refine --config config.yaml

accent:
	python3 -m src.g2p.proxy $(TEXT)

gemini:
	python3 -m src.g2p.gemini_tts $(TEXT) --out outputs/out.pcm

speak:
	python3 -m src.g2p.speak $(TEXT) --out outputs/speak.wav

voice:
	python3 -m src.g2p.xtts_synthesize $(TEXT) --speaker $(if $(SPEAKER),$(SPEAKER),data/train/user_voice_sample/example_16k.wav) --out $(if $(OUT),$(OUT),outputs/user_voice.wav) --language kab

mms:
	python3 -m src.g2p.mms_synthesize $(TEXT) --out $(if $(OUT),$(OUT),outputs/mms_kabyle.wav)

learn:
	python3 -m src.learn.ingest --songs $(SONGS) --config config.yaml

dataset:
	python3 -m src.train.prepare_dataset --songs $(SONGS) --config config.yaml

commonvoice:
	python3 -m src.train.prepare_common_voice --archive $(ARCHIVE) --out $(if $(OUT),$(OUT),data/train/common_voice_kabyle) --hours $(if $(HOURS),$(HOURS),20) $(if $(GENDER),--gender $(GENDER),)

train:
	python3 -m src.train.train_tts --data data/train/common_voice_kabyle/metadata_train.csv --config config.yaml

test:
	python3 -m pytest -q

clean:
	rm -rf data/audio/* data/lyrics/* data/segments/* data/align/* data/manifests/*.jsonl models/* outputs/*