"""Assemble only the browser assets. Run from repository root."""

import sys
from pathlib import Path
from shutil import copyfile

out = Path("tmp/pages")
out.mkdir(parents=True, exist_ok=True)
runtime = Path(sys.argv[1]) / "onnxruntime-web/dist"
static = Path("project/demo/static")
web = Path("project/web")
for name in [
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
]:
    copyfile(runtime / name, out / name)
for pattern in ["*.txt", "*.onnx", "*.json", "browser.js", "clips/*.wav"]:
    for file in web.glob(pattern):
        target = out / file.relative_to(web)
        target.parent.mkdir(exist_ok=True)
        copyfile(file, target)
assert len(list((out / "clips").glob("*.wav"))) == 50
for name in ["styles.css", "app.js", "studio.js"]:
    copyfile(static / name, out / name)
html = (
    (static / "index.html")
    .read_text()
    .replace("/static/", "./")
    .replace('href="/"', 'href="./"')
)
html = html.replace(
    '<script src="./app.js',
    '<script defer src="./ort.wasm.min.js"></script><script defer src="./browser.js"></script><script src="./app.js',
)
html = html.replace("Processed locally", "Audio stays in your browser").replace(
    "<footer>", '<footer><a href="./credits.txt">Audio &amp; model credits</a>'
)
(out / "index.html").write_text(html)
