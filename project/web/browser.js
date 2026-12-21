// GitHub Pages runs both models locally with ONNX Runtime Web.
ort.env.wasm.numThreads = 1;
const settings = fetch("./config.json").then((r) => r.json());
const sessions = {};
async function getModel(name) {
  if (!sessions[name])
    sessions[name] = ort.InferenceSession.create("./" + name + ".onnx", {
      executionProviders: ["wasm"],
    }).catch((e) => {
      delete sessions[name];
      throw e;
    });
  return sessions[name];
}
const filters = fetch("./filters.json").then((r) => r.json());
async function convert(audio, up, down) {
  const kernel = (await filters)[up],
    center = (kernel.length - 1) / 2;
  const output = new Float32Array(Math.ceil((audio.length * up) / down));
  for (let i = 0; i < output.length; i++) {
    const k = i * down + center;
    let sum = 0;
    for (
      let j = Math.max(0, Math.ceil((k - 2 * center) / up));
      j <= Math.min(audio.length - 1, Math.floor(k / up));
      j++
    )
      sum += audio[j] * kernel[k - j * up];
    output[i] = sum;
  }
  return output;
}
async function localPrediction(file, hybrid) {
  const config = await settings;
  const { classes, threshold, indices, boost } = config;
  const ctx = new OfflineAudioContext(1, 1, 44100);
  const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
  const duration = Math.min(decoded.duration, 60);
  const cnn = await getModel("compact");
  const mono = new Float32Array(Math.round(duration * 44100));
  for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
    const a = decoded.getChannelData(ch);
    for (let i = 0; i < mono.length; i++)
      mono[i] += a[i] / decoded.numberOfChannels;
  }
  const audio = await convert(mono, 1, 2);
  const timeline = [],
    overlaps = [],
    scores = classes.map(() => 0);
  let highest = -1,
    features,
    offset = 0;
  const started = performance.now();
  for (let start = 0; ; start += 55125) {
    start = Math.max(0, Math.min(start, audio.length - 110250));
    const windowData = new Float32Array(110250);
    windowData.set(audio.subarray(start, start + 110250));
    const result = await cnn.run({
      audio: new ort.Tensor("float32", windowData, [1, 1, 110250]),
    });
    const data = result.scores.data;
    const max = Math.max(...data);
    const label = classes[data.indexOf(max)];
    timeline.push({
      start_seconds: start / 22050,
      end_seconds: Math.min(duration, start / 22050 + 5),
      label: max >= threshold ? label : "unknown_sound",
      confidence: max,
    });
    if (max > highest) {
      highest = max;
      features = result.features.data;
      offset = start / 22050;
    }
    data.forEach((v, i) => (scores[i] += v));
    if (start + 110250 >= audio.length) break;
  }
  const elapsed = performance.now() - started;
  scores.forEach((v, i) => (scores[i] = v / timeline.length));
  const cnnScores = scores.slice();
  if (hybrid) {
    const yam = await getModel("yamnet");
    const samples = await convert(audio, 320, 441);
    const wave = new Float32Array(Math.max(samples.length, 16000));
    wave.set(samples);
    const output = await yam.run({
      waveform: new ort.Tensor("float32", wave, [wave.length]),
    });
    const frames = output[yam.outputNames[0]];
    for (let f = 0; f < frames.dims[0]; f++) {
      const labels = [];
      classes.forEach((key, i) => {
        if (!indices[key]) return;
        const score = Math.max(
          ...indices[key].map((j) => frames.data[f * frames.dims[1] + j]),
        );
        if (score >= 0.4) labels.push(key);
        scores[i] = Math.max(scores[i], Math.min(1, score + (boost[key] || 0)));
      });
      if (labels.length >= 2)
        overlaps.push({ start: +(f * 0.48).toFixed(2), labels });
    }
  }
  const top_predictions = classes
    .map((label, i) => ({ label, confidence: scores[i] }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 3);
  const { label: predicted_class, confidence } = top_predictions[0];
  const accepted = confidence >= threshold;
  if (timeline.length === 1)
    Object.assign(timeline[0], {
      label: accepted ? predicted_class : "unknown_sound",
      confidence,
    });
  const energy = new Float32Array(216);
  features.forEach((v, i) => (energy[i % 216] += v));
  const spectrogram = {
    height: 64,
    width: 216,
    values: Array.from(features, (v) =>
      Math.floor(Math.min(255, Math.max(0, (v + 3) * 42.5))),
    ),
    salient_time_seconds:
      offset + (energy.indexOf(Math.max(...energy)) * 512) / 22050,
    note: "Based on signal energy. Longer timelines show CNN windows.",
  };
  return {
    predicted_class,
    confidence,
    accepted,
    confidence_threshold: threshold,
    unknown_score: 1 - confidence,
    model: "FP32",
    hybrid_active: hybrid,
    compactTop: classes
      .map((label, i) => ({ label, confidence: cnnScores[i] }))
      .sort((a, b) => b.confidence - a.confidence)[0],
    training_scope: "2360 clips",
    analyzed_duration_seconds: duration,
    preprocessing_and_inference_ms: elapsed,
    top_predictions,
    overlaps,
    timeline,
    spectrogram,
  };
}
