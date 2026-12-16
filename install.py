"""Install dependencies for the Fish S2 Pro ComfyUI nodes.

ComfyUI owns torch, torchaudio, transformers and tokenizers. This script never
installs or upgrades them; it only adds the codec packages and small helpers the
nodes import.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

PYTHON = sys.executable

# (import name, pip name, extra pip flags)
PACKAGES = [
    ("dac", "descript-audio-codec", ["--no-deps"]),
    ("audiotools", "descript-audiotools", ["--no-deps"]),
    ("soundfile", "soundfile", []),
    ("safetensors", "safetensors", []),
    ("huggingface_hub", "huggingface_hub", []),
]


def is_installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def pip_install(package: str, flags: list[str]) -> bool:
    command = [PYTHON, "-m", "pip", "install", *flags, package]
    print(f"[FishS2Pro] Running: {' '.join(command)}")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FishS2Pro] Failed to install {package}:\n{result.stderr}")
        return False
    return True


def main() -> None:
    missing = [(module, package, flags) for module, package, flags in PACKAGES if not is_installed(module)]
    if not missing:
        print("[FishS2Pro] Dependencies already installed.")
        return

    print("[FishS2Pro] Installing:", ", ".join(package for _, package, _ in missing))
    failed = []
    for module, package, flags in missing:
        if not pip_install(package, flags):
            failed.append(package)

    if failed:
        print(
            "[FishS2Pro] Could not install: "
            + ", ".join(failed)
            + ". Install them manually and restart ComfyUI."
        )
        return

    print("[FishS2Pro] Done. Restart ComfyUI to load the nodes.")


if __name__ == "__main__":
    main()
