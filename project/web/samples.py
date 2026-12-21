"""Bundle one attributed, unchanged dataset sample per label."""

import shutil
from pathlib import Path

from project.demo.app import SAMPLES, library

root = Path("project/web")
(root / "clips").mkdir(exist_ok=True)
clips = library()
for alias, key in zip(
    ("dog", "rain", "bells", "cough"), ("dog", "rain", "church_bells", "coughing")
):
    clips[key] = Path("data/esc50/audio") / SAMPLES[alias]
credits = """HearSafe • Educational sound library
Unmodified excerpts from ESC-50 by Karol J. Piczak, CC BY-NC 3.0.
https://github.com/karoldvl/ESC-50 • See ESC50.txt for original recording credits.
Mini Speech Commands by Pete Warden, Google, CC BY 4.0
https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip
https://creativecommons.org/licenses/by/4.0/
ONNX Runtime Web 1.20.1, Microsoft (ORT.txt)
YAMNet, Google Research, ONNX conversion by Rostrum Studios (Apache.txt)
https://huggingface.co/rostrumstudios/yamnet

"""
for key, path in clips.items():
    shutil.copyfile(path, root / "clips" / f"{key}.wav")
    credits += f"{key} — {path.resolve().relative_to(Path('data').resolve())}\n"
(root / "credits.txt").write_text(credits)
