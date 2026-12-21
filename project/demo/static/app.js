const fileInput = document.querySelector("#wav-file");
const recordButton = document.querySelector("#record-button");
const stopButton = document.querySelector("#stop-button");
const clearButton = document.querySelector("#clear-button");
const analyzeButton = document.querySelector("#analyze-button");
const message = document.querySelector("#message");
const inputState = document.querySelector("#input-state");
const timer = document.querySelector("#recording-timer");
const recordControl = document.querySelector(".record-control");
const audioPreview = document.querySelector("#audio-preview");
const audioPlayer = document.querySelector("#audio-player");
const canvas = document.querySelector("#waveform");
const waveformLabel = document.querySelector("#waveform-label");
const context = canvas.getContext("2d");
const levelMeter = document.querySelector("#input-level-meter");
const evidencePanel = document.querySelector("#analysis-evidence");
const spectrogramCanvas = document.querySelector("#spectrogram");
const spectrogramContext = spectrogramCanvas.getContext("2d");

let currentFile = null;
let currentObjectUrl = null;
let mediaRecorder = null;
let microphoneStream = null;
let recordedChunks = [];
let recordingStartedAt = 0;
let timerInterval = null;
let maximumTimer = null;
let liveAudioContext = null;
let liveSource = null;
let liveAnalyser = null;
let liveFrame = null;

const deck = document.querySelector(".deck");
const samplesPanel = document.querySelector("#samples");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let idleFrame;

function ruler(duration = 5) {
  const ticks = Array.from({ length: 6 }, (_, i) => {
    const tick = document.createElement("span");
    tick.textContent = Number(((duration * i) / 5).toFixed(1)) + "s";
    return tick;
  });
  document.querySelector("#ruler").replaceChildren(...ticks);
}

function drawBaseline() {
  cancelAnimationFrame(idleFrame);
  ruler();
  const { width: w, height: h } = canvas;
  const gradient = context.createLinearGradient(0, 0, w, 0);
  [
    "#3264ff00",
    "#428aff",
    "#49edff",
    "#a691ff",
    "#7955ff",
    "#356cff00",
  ].forEach((color, i) => gradient.addColorStop(i / 5, color));
  let last = -Infinity;
  function paint(now) {
    if (now - last < 32 && !reduced.matches) {
      idleFrame = requestAnimationFrame(paint);
      return;
    }
    last = now;
    const t = now * 0.00055;
    context.clearRect(0, 0, w, h);
    context.strokeStyle = gradient;
    context.lineWidth = 1.55;
    for (let i = 0; i < 52; i++) {
      const a = i / 51;
      context.beginPath();
      context.globalAlpha = 0.32 + 0.5 * Math.pow(Math.cos(a * 3.14), 6);
      for (let x = 0; x <= w; x += 4) {
        const u = x / w;
        const peak = (center, spread) =>
          Math.exp(-(((u - center) / spread) ** 2));
        const wave =
          Math.sin(24 * u - 4 * a + t) * peak(0.31, 0.16) * 0.69 +
          Math.sin(19 * u + 3 * a - t) * peak(0.53, 0.19) +
          Math.cos(30 * u - 4 * a + t * 0.8) * peak(0.71, 0.14) * 0.76;
        context.lineTo(
          x,
          h * (0.5 + 0.285 * wave + 0.038 * Math.sin(40 * u + a * 6 + t)),
        );
      }
      context.stroke();
    }
    context.globalAlpha = 1;
    if (!reduced.matches) idleFrame = requestAnimationFrame(paint);
  }
  paint(0);
}

function busy(value) {
  deck.classList.toggle("busy", value);
  for (const control of [
    document.querySelector("[data-open=stream]"),
    document.querySelector("#engine"),
    document.querySelector("#edit"),
    recordButton,
    fileInput,
    clearButton,
    analyzeButton,
    ...samplesPanel.querySelectorAll("button"),
  ])
    control.disabled = value;
  analyzeButton.hidden = !currentFile || value;
}

async function selectClip(getFile) {
  if (deck.classList.contains("busy")) return;
  busy(true);
  try {
    const file = await getFile();
    if (!file || !/\.wav$/i.test(file.name) || file.size > 20 * 1024 * 1024)
      throw Error("Choose a WAV file up to 20 MB.");
    const buffer = await decodeAndDraw(file);
    showSelectedAudio(
      file,
      file.name + " · " + buffer.duration.toFixed(1) + " seconds",
    );
  } catch (error) {
    clearAudio();
    message.textContent = error.message;
  } finally {
    busy(false);
  }
}

for (const button of document.querySelectorAll("[data-open]"))
  button.onclick = () =>
    document.getElementById(button.dataset.open).showModal();
for (const button of document.querySelectorAll(".close"))
  button.onclick = () => button.closest("dialog").close();
document.querySelector("#library input").oninput = (event) => {
  const query = event.target.value.trim().toLowerCase();
  for (const item of document.querySelectorAll("#library li"))
    item.hidden = !item.textContent.toLowerCase().includes(query);
  document.querySelector("#none").hidden = !!document.querySelector(
    "#library li:not([hidden])",
  );
};
for (const button of samplesPanel.querySelectorAll("[data-sample]")) {
  button.onclick = () =>
    selectClip(async () => {
      const response = await fetch(
        typeof localPrediction === "function"
          ? "./clips/" +
              ({ cough: "coughing", bells: "church_bells" }[
                button.dataset.sample
              ] || button.dataset.sample) +
              ".wav"
          : "/api/sample/" + button.dataset.sample,
      );
      if (!response.ok)
        throw Error(
          "Local ESC-50 sample unavailable. Choose a WAV file instead.",
        );
      const sample = new File(
        [await response.blob()],
        button.textContent.trim() + ".wav",
        {
          type: "audio/wav",
        },
      );
      sample.isSample = true;
      return sample;
    });
}
deck.ondragover = (event) => {
  event.preventDefault();
  deck.classList.add("drag");
};
deck.ondragleave = () => deck.classList.remove("drag");
deck.ondrop = (event) => {
  event.preventDefault();
  deck.classList.remove("drag");
  const file = event.dataTransfer.files[0];
  selectClip(() => file);
};

let previewBuffer;
function drawWaveform(buffer) {
  previewBuffer = buffer;
  cancelAnimationFrame(idleFrame);
  ruler(buffer.duration);
  const samples = buffer.getChannelData(0);
  const stride = Math.max(1, Math.floor(samples.length / canvas.width));
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = "#68dcff";
  context.lineWidth = 2;
  context.beginPath();
  for (let x = 0; x < canvas.width; x += 1) {
    let min = 1;
    let max = -1;
    const start = x * stride;
    for (
      let index = 0;
      index < stride && start + index < samples.length;
      index += 1
    ) {
      min = Math.min(min, samples[start + index]);
      max = Math.max(max, samples[start + index]);
    }
    context.moveTo(x, ((1 + min) * canvas.height) / 2);
    context.lineTo(x, ((1 + max) * canvas.height) / 2);
  }
  context.stroke();
}

function startLiveVisualization(stream) {
  liveAudioContext = new AudioContext();
  liveSource = liveAudioContext.createMediaStreamSource(stream);
  liveAnalyser = liveAudioContext.createAnalyser();
  liveAnalyser.fftSize = 512;
  liveAnalyser.smoothingTimeConstant = 0.75;
  liveSource.connect(liveAnalyser);
  const samples = new Uint8Array(liveAnalyser.fftSize);

  const render = () => {
    liveAnalyser.getByteTimeDomainData(samples);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = "#68dcff";
    context.lineWidth = 3;
    context.beginPath();
    let sumSquares = 0;
    samples.forEach((sample, index) => {
      const value = (sample - 128) / 128;
      sumSquares += value * value;
      const x = (index * canvas.width) / (samples.length - 1);
      const y = ((1 + value) * canvas.height) / 2;
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
    if (document.querySelector("#spatial").ariaPressed === "true")
      spectrum(context, liveAnalyser);
    const rms = Math.sqrt(sumSquares / samples.length);
    levelMeter.style.width = `${Math.min(100, rms * 450)}%`;
    liveFrame = requestAnimationFrame(render);
  };
  render();
}

async function stopLiveVisualization() {
  if (liveFrame) cancelAnimationFrame(liveFrame);
  liveFrame = null;
  levelMeter.style.width = "0%";
  liveSource?.disconnect();
  liveAnalyser?.disconnect();
  liveSource = null;
  liveAnalyser = null;
  if (liveAudioContext) await liveAudioContext.close();
  liveAudioContext = null;
}

function encodeWav(audioBuffer) {
  const samples = audioBuffer.getChannelData(0);
  const output = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(output);
  const writeText = (offset, text) => {
    for (let index = 0; index < text.length; index += 1)
      view.setUint8(offset + index, text.charCodeAt(index));
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, audioBuffer.sampleRate, true);
  view.setUint32(28, audioBuffer.sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, index) => {
    const limited = Math.max(-1, Math.min(1, sample));
    view.setInt16(
      44 + index * 2,
      limited < 0 ? limited * 32768 : limited * 32767,
      true,
    );
  });
  return new Blob([output], { type: "audio/wav" });
}

async function decodeAndDraw(file) {
  const audioContext = new AudioContext();
  const buffer = await audioContext.decodeAudioData(await file.arrayBuffer());
  drawWaveform(buffer);
  await audioContext.close();
  return buffer;
}

function resetResult() {
  document.querySelector("#edit").hidden = !currentFile;
  deck.dispatchEvent(new Event("clipchange"));
  samplesPanel.hidden = false;
  document.querySelector("#result-content").hidden = true;
  document.querySelector("#result-empty").hidden = false;
  evidencePanel.hidden = true;
}

function showSelectedAudio(file, label) {
  currentFile = file;
  deck.classList.add("loaded");
  analyzeButton.hidden = false;
  timer.textContent = formatTime(audioPlayer.duration || 0);
  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = URL.createObjectURL(file);
  audioPlayer.src = currentObjectUrl;
  if (file.isSample) {
    audioPlayer.play().catch(() => {});
  }
  audioPreview.hidden = false;
  analyzeButton.disabled = false;
  inputState.textContent = "Audio ready";
  waveformLabel.textContent = label;
  message.textContent = "";
  resetResult();
}

function clearAudio() {
  previewBuffer = null;
  currentFile = null;
  deck.classList.remove("loaded");
  analyzeButton.hidden = true;
  fileInput.value = "";
  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = null;
  audioPlayer.pause();
  audioPlayer.removeAttribute("src");
  audioPlayer.load();
  audioPreview.hidden = true;
  analyzeButton.disabled = true;
  inputState.textContent = "Waiting for audio";
  waveformLabel.textContent =
    "Record up to 5 seconds or drop a WAV file here (max 20 MB)";
  message.textContent = "";
  timer.textContent = "00:00";
  resetResult();
  drawBaseline();
}

audioPlayer.onloadedmetadata = () => {
  timer.textContent = formatTime(Math.round(audioPlayer.duration));
};
fileInput.onchange = () => {
  const file = fileInput.files[0];
  if (file) selectClip(() => file);
};

function updateTimer() {
  const elapsed = Math.min(5, (Date.now() - recordingStartedAt) / 1000);
  timer.textContent = `00:${String(Math.floor(elapsed)).padStart(2, "0")}`;
}

async function beginRecording() {
  message.textContent = "";
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    message.textContent =
      "Microphone recording is not supported in this browser. Upload a WAV file instead.";
    return;
  }
  try {
    busy(true);
    inputState.textContent = "Waiting for microphone permission";
    microphoneStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
      },
    });
    clearAudio();
    cancelAnimationFrame(idleFrame);
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(microphoneStream);
    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) recordedChunks.push(event.data);
    });
    mediaRecorder.addEventListener("stop", finishRecording);
    mediaRecorder.start();
    startLiveVisualization(microphoneStream);
    recordingStartedAt = Date.now();
    recordButton.hidden = true;
    stopButton.hidden = false;
    recordControl.classList.add("is-recording");
    inputState.textContent = "Recording — live input";
    waveformLabel.textContent = "Live microphone waveform";
    timer.textContent = "00:00";
    timerInterval = window.setInterval(updateTimer, 200);
    maximumTimer = window.setTimeout(stopRecording, 5000);
  } catch {
    inputState.textContent = "Waiting for audio";
    busy(false);
    microphoneStream?.getTracks().forEach((track) => track.stop());
    message.textContent =
      "Microphone access was not available. Allow access or upload a WAV file.";
  }
}

function stopRecording() {
  if (mediaRecorder?.state === "recording") mediaRecorder.stop();
}

async function finishRecording() {
  window.clearInterval(timerInterval);
  window.clearTimeout(maximumTimer);
  await stopLiveVisualization();
  microphoneStream?.getTracks().forEach((track) => track.stop());
  microphoneStream = null;
  recordButton.hidden = false;
  stopButton.hidden = true;
  recordControl.classList.remove("is-recording");
  try {
    const recordedBlob = new Blob(recordedChunks, {
      type: mediaRecorder.mimeType,
    });
    const audioContext = new AudioContext();
    const decoded = await audioContext.decodeAudioData(
      await recordedBlob.arrayBuffer(),
    );
    const wavFile = new File([encodeWav(decoded)], "microphone-recording.wav", {
      type: "audio/wav",
    });
    drawWaveform(decoded);
    await audioContext.close();
    showSelectedAudio(
      wavFile,
      `Microphone recording · ${decoded.duration.toFixed(1)} seconds`,
    );
  } catch {
    inputState.textContent = "Waiting for audio";
    message.textContent =
      "The recording could not be prepared. Try recording again or upload a WAV file.";
    drawBaseline();
  } finally {
    busy(false);
  }
}

function renderTopPredictions(predictions) {
  const list = document.querySelector("#top-predictions");
  list.replaceChildren();
  predictions.forEach((prediction) => {
    const item = document.createElement("li");
    const copy = document.createElement("div");
    copy.className = "prediction-copy";
    const label = document.createElement("span");
    label.textContent = prediction.label.replaceAll("_", " ");
    const bar = document.createElement("span");
    bar.className = "prediction-bar";
    const fill = document.createElement("i");
    fill.style.width = `${prediction.confidence * 100}%`;
    bar.append(fill);
    copy.append(label, bar);
    const value = document.createElement("strong");
    value.textContent = `${(prediction.confidence * 100).toFixed(1)}%`;
    item.append(copy, value);
    list.append(item);
  });
}

function spectrogramColor(value) {
  const normalized = value / 255;
  if (normalized < 0.5) {
    const ratio = normalized * 2;
    return [12 + ratio * 25, 30 + ratio * 105, 45 + ratio * 115];
  }
  const ratio = (normalized - 0.5) * 2;
  return [37 + ratio * 210, 135 + ratio * 80, 160 - ratio * 100];
}

function drawSpectrogram(data) {
  const source = document.createElement("canvas");
  source.width = data.width;
  source.height = data.height;
  const sourceContext = source.getContext("2d");
  const pixels = sourceContext.createImageData(data.width, data.height);
  data.values.forEach((value, index) => {
    const [red, green, blue] = spectrogramColor(value);
    const target = index * 4;
    pixels.data[target] = red;
    pixels.data[target + 1] = green;
    pixels.data[target + 2] = blue;
    pixels.data[target + 3] = 255;
  });
  sourceContext.putImageData(pixels, 0, 0);
  spectrogramContext.imageSmoothingEnabled = false;
  spectrogramContext.clearRect(
    0,
    0,
    spectrogramCanvas.width,
    spectrogramCanvas.height,
  );
  spectrogramContext.drawImage(
    source,
    0,
    0,
    spectrogramCanvas.width,
    spectrogramCanvas.height,
  );
  document.querySelector("#spectrogram-note").textContent =
    `Strongest evidence near ${data.salient_time_seconds.toFixed(2)} s. ${data.note}`;
}

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.floor(seconds % 60);
  return `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
}

function renderTimeline(rows) {
  const timeline = document.querySelector("#timeline");
  timeline.replaceChildren();
  rows.forEach((row) => {
    const item = document.createElement("li");
    const time = document.createElement("time");
    time.textContent = `${formatTime(row.start_seconds)}–${formatTime(row.end_seconds)}`;
    const label = document.createElement("span");
    label.textContent = row.label.replaceAll("_", " ");
    const confidence = document.createElement("strong");
    confidence.textContent = `${(row.confidence * 100).toFixed(0)}%`;
    item.append(time, label, confidence);
    timeline.append(item);
  });
}

recordButton.addEventListener("click", beginRecording);
stopButton.addEventListener("click", stopRecording);
clearButton.addEventListener("click", clearAudio);

analyzeButton.addEventListener("click", async () => {
  if (!currentFile) return;
  busy(true);
  analyzeButton.hidden = false;
  analyzeButton.textContent = "Analyzing…";
  inputState.textContent = "Analyzing";
  message.textContent = "";
  try {
    if (typeof localPrediction === "function")
      message.textContent =
        "Processing on this device. The first run downloads the models.";
    const data = await predict(currentFile);
    message.textContent = "";
    const rawPrediction = data.predicted_class.replaceAll("_", " ");
    document.querySelector("#result-label").textContent = rawPrediction;
    document.querySelector("#result-detail").textContent = data.accepted
      ? "Match score above the demo threshold."
      : "Low confidence — this is the model's best guess, not a reliable match.";
    document.querySelector("#confidence").textContent =
      `${(data.confidence * 100).toFixed(1)}%`;
    document.querySelector("#threshold").textContent =
      `${(data.confidence_threshold * 100).toFixed(1)}%`;
    document.querySelector("#raw-prediction").textContent = rawPrediction;
    document.querySelector("#latency").textContent =
      `${data.preprocessing_and_inference_ms.toFixed(2)} ms`;
    document.querySelector("#model-name").textContent = data.hybrid_active
      ? `${data.model} + AudioSet`
      : `${data.model} final`;
    document.querySelector("#training-scope").textContent = data.training_scope
      .replace("all_", "")
      .replace("_selected_clips", " clips")
      .replaceAll("_", " ");
    document.querySelector("#unknown-score").textContent =
      `${(data.unknown_score * 100).toFixed(1)}%`;
    document.querySelector("#analyzed-duration").textContent =
      `${data.analyzed_duration_seconds.toFixed(1)} s`;
    document.querySelector("#confidence-meter").style.width =
      `${data.confidence * 100}%`;
    document.querySelector("#threshold-marker").style.left =
      `${data.confidence_threshold * 100}%`;
    const badge = document.querySelector("#decision-badge");
    badge.textContent = data.accepted ? "Recognized" : "Low confidence";
    badge.classList.toggle("rejected", !data.accepted);
    renderTopPredictions(data.top_predictions);
    drawSpectrogram(data.spectrogram);
    renderTimeline(data.timeline);
    document.querySelector("#result-empty").hidden = true;
    document.querySelector("#result-content").hidden = false;
    samplesPanel.hidden = true;
    evidencePanel.hidden = false;
    inputState.textContent = "Analysis complete";
    logResult(data);
    deck.dispatchEvent(new CustomEvent("prediction", { detail: data }));
    document.querySelector("#result-content").scrollIntoView({
      behavior: reduced.matches ? "instant" : "smooth",
      block: "nearest",
    });
  } catch (error) {
    message.textContent = error.message;
    inputState.textContent = "Audio ready";
  } finally {
    analyzeButton.disabled = false;
    busy(false);
    analyzeButton.textContent = "Analyze this sound";
  }
});

drawBaseline();
const tips = [
  "Start recording just before the sound. Leave a little room at the end to capture the whole event.",
  "Pause background music and keep one sound in the foreground.",
  "If playback sounds distorted, move the microphone a little farther away.",
  "Compare the closest matches. Similar scores mean the first label may be unreliable.",
];
let tipIndex = 0;
function showTip() {
  document.querySelector("#tip").textContent = tips[tipIndex];
  document.querySelector("#tip-count").textContent =
    "0" + (tipIndex + 1) + " / 04";
}
showTip();
document.querySelector("#next-tip").onclick = () => {
  tipIndex = (tipIndex + 1) % tips.length;
  showTip();
};
document.querySelector("#shuffle").onclick = () => {
  const choices = [...samplesPanel.querySelectorAll("[data-sample]")];
  choices[Math.floor(Math.random() * choices.length)].click();
};
const recent = document.querySelector("#recent");
const rows = [];
function logResult(data) {
  const row = [
    new Date().toISOString(),
    data.predicted_class,
    (100 * data.confidence).toFixed(1),
    data.accepted ? "Recognized" : "Uncertain",
    data.analyzed_duration_seconds.toFixed(1),
  ];
  row.push("");
  rows.unshift(row);
  rows.splice(10);
  recent.hidden = false;
  recent.querySelector("ol").replaceChildren(
    ...rows.map(([iso, label, score, status, duration]) => {
      const li = document.createElement("li");
      for (const value of [
        new Date(iso).toLocaleTimeString("en-GB"),
        label.replaceAll("_", " "),
        score + "%",
        status,
        duration + "s",
      ]) {
        const cell = document.createElement("span");
        cell.textContent = value;
        li.append(cell);
      }
      return li;
    }),
  );
}
document.querySelector("#forget").onclick = () => {
  rows.length = 0;
  recent.hidden = true;
  recent.querySelector("ol").replaceChildren();
};
document.querySelector("#export").onclick = () => {
  const csv = [
    "time_utc,prediction,match_percent,status,seconds,feedback",
    ...rows.map((row) => row.join(",")),
  ].join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = "HearSafe-session.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
