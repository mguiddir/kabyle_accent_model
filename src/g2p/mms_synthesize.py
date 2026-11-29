import argparse
from pathlib import Path

MODEL_ID = "facebook/mms-tts-kab"


def synthesize(text, out_path, seed=0):
    if not text.strip():
        raise ValueError("Text must not be empty")

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from scipy.io import wavfile
    from transformers import AutoTokenizer, VitsConfig, VitsModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    checkpoint = load_file(hf_hub_download(MODEL_ID, "model.safetensors"))
    converted = {}
    for key, value in checkpoint.items():
        if key.endswith(".weight_g"):
            key = key[:-len("weight_g")] + "parametrizations.weight.original0"
        elif key.endswith(".weight_v"):
            key = key[:-len("weight_v")] + "parametrizations.weight.original1"
        converted[key] = value

    model = VitsModel(VitsConfig.from_pretrained(MODEL_ID))
    model.load_state_dict(converted, strict=True)
    model = model.to(device)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    torch.manual_seed(seed)
    with torch.inference_mode():
        waveform = model(**inputs).waveform[0].cpu().numpy()

    audio = np.nan_to_num(waveform)
    audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(output), model.config.sampling_rate, audio)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Synthesize Kabyle with Meta's noncommercial MMS VITS model"
    )
    parser.add_argument("text", nargs="+")
    parser.add_argument("--out", default="outputs/mms_kabyle.wav")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        output = synthesize(" ".join(args.text), args.out, seed=args.seed)
    except ImportError as exc:
        parser.exit(
            1,
            "ERROR: install a CUDA-enabled PyTorch build for your GPU and "
            'Transformers 4.x with: pip install "transformers>=4.40,<5"\n',
        )
    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"DEVICE: {device}")
    print(f"WROTE: {output.resolve()}")


if __name__ == "__main__":
    main()
