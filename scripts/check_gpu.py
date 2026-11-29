import json
import platform
import shutil
import subprocess
import sys


def report_windows_adapters():
    if platform.system() != "Windows":
        return

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        print("WINDOWS_ADAPTERS=unavailable (PowerShell not found)")
        return

    query = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            [shell, "-NoProfile", "-Command", query],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("WINDOWS_ADAPTERS=error:", exc)
        return

    if result.returncode != 0:
        print("WINDOWS_ADAPTERS=error:", result.stderr.strip() or result.returncode)
        return

    try:
        adapters = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        print("WINDOWS_ADAPTERS=error: invalid PowerShell response:", exc)
        return

    if isinstance(adapters, dict):
        adapters = [adapters]
    if not adapters:
        print("WINDOWS_ADAPTERS=none reported")
        return

    for adapter in adapters:
        print(
            "VIDEO_ADAPTER:",
            adapter.get("Name", "unknown"),
            "| driver:",
            adapter.get("DriverVersion", "unknown"),
            "| AdapterRAM bytes:",
            adapter.get("AdapterRAM", "unknown"),
        )


def report_nvidia_smi():
    executable = shutil.which("nvidia-smi")
    if executable is None:
        print("NVIDIA_SMI=not found")
        return

    command = [
        executable,
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("NVIDIA_SMI=error:", exc)
        return

    if result.returncode == 0:
        print("NVIDIA_SMI:")
        print(result.stdout.strip() or "(no NVIDIA GPU reported)")
    else:
        print("NVIDIA_SMI=error:", result.stderr.strip() or result.returncode)


def report_torch_cuda():
    try:
        import torch
    except (ImportError, OSError) as exc:
        print("PYTORCH=unavailable:", exc)
        print("CUDA_READY=unknown")
        return

    print("PYTORCH_VERSION=", torch.__version__)
    print("PYTORCH_CUDA_BUILD=", torch.version.cuda or "CPU-only")
    try:
        cuda_ready = torch.cuda.is_available()
    except RuntimeError as exc:
        print("CUDA_QUERY=error:", exc)
        print("CUDA_READY=no")
        return

    print("CUDA_READY=", "yes" if cuda_ready else "no")
    if not cuda_ready:
        if torch.version.cuda is None:
            print("HINT=install a CUDA-enabled PyTorch build for an NVIDIA GPU")
        else:
            print("HINT=check the NVIDIA driver and PyTorch/CUDA compatibility")
        return

    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        memory_gib = properties.total_memory / (1024 ** 3)
        print(
            "CUDA_DEVICE:",
            index,
            properties.name,
            "| VRAM GiB:",
            round(memory_gib, 2),
        )


def main():
    print("SYSTEM=", platform.platform())
    print("PYTHON=", sys.version.split()[0])
    report_windows_adapters()
    report_nvidia_smi()
    report_torch_cuda()
    print("NOTE=This checks CUDA visibility; it does not guarantee a TTS training recipe will fit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
