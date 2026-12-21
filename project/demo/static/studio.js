const $ = (id) => document.getElementById(id);
const pretty = (s) => s.replaceAll("_", " ");
const percent = (n) => (100 * n).toFixed(1) + "%";
const choose = (list) => list[Math.floor(Math.random() * list.length)];
function el(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
function theme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $("theme").textContent = dark ? "☀" : "☾";
}
theme(localStorage.hearsafe === "dark");
$("theme").onclick = () => {
  theme(!document.documentElement.classList.contains("dark"));
  localStorage.hearsafe = document.documentElement.classList.contains("dark")
    ? "dark"
    : "light";
};
$("present").onclick = async () => {
  if (document.fullscreenElement) return document.exitFullscreen();
  if (document.body.classList.contains("stage")) return stage(false);
  try {
    await document.documentElement.requestFullscreen();
  } catch {
    stage(true);
  }
};
function stage(on) {
  document.body.classList.toggle("stage", on);
  $("present").textContent = on ? "Exit presentation" : "⛶ Present";
}
document.onfullscreenchange = () => stage(!!document.fullscreenElement);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !document.fullscreenElement) stage(false);
});
$("engine").onchange = resetResult;
const inBrowser = typeof localPrediction === "function";
function sampleUrl(key) {
  return inBrowser
    ? "./clips/" + encodeURIComponent(key) + ".wav"
    : "/api/clip/" + encodeURIComponent(key);
}
async function predict(file) {
  if (inBrowser) return localPrediction(file, $("engine").value === "true");
  const payload = new FormData();
  payload.append("file", file, "sound.wav");
  const res = await fetch("/api/predict?hybrid=" + $("engine").value, {
    method: "POST",
    body: payload,
  });
  if (!res.ok) throw Error((await res.json()).detail || "Analysis unavailable");
  return res.json();
}
async function clip(key) {
  const res = await fetch(sampleUrl(key));
  if (!res.ok) throw Error("Sample unavailable");
  const file = new File([await res.blob()], pretty(key) + ".wav", {
    type: "audio/wav",
  });
  file.isSample = true;
  return file;
}
let catalog = {};
function chart() {
  const order = $("sort").selectedIndex;
  const keys = Object.keys(catalog).sort((a, b) =>
    order === 2
      ? a.localeCompare(b)
      : (order === 0 ? 1 : -1) *
        (catalog[b][1] - catalog[b][0] - (catalog[a][1] - catalog[a][0])),
  );
  $("charts").replaceChildren(
    ...keys.map((k) => {
      const box = el("details", "");
      box.append(
        el(
          "summary",
          pretty(k) +
            " · " +
            percent(catalog[k][0]) +
            " → " +
            percent(catalog[k][1]),
        ),
      );
      for (const i of [0, 1]) {
        const bar = el("meter", "");
        bar.value = catalog[k][i];
        bar.setAttribute("aria-label", i ? "Hybrid" : "CNN");
        box.append(bar);
      }
      return box;
    }),
  );
}
$("sort").onchange = chart;
$("round").disabled = true;
(inBrowser
  ? settings.then((c) => c.catalog)
  : fetch("/api/catalog").then((r) => r.json())
)
  .then((data) => {
    catalog = data;
    chart();
    $("round").disabled = false;
    const list = document.querySelector("#library ul");
    list.replaceChildren();
    for (const key of Object.keys(data).sort()) {
      const li = el("li", "");
      list.append(li);
      const btn = el(
        "button",
        "▷ " + (key === "speech" ? "Human speech" : pretty(key)),
      );
      btn.disabled = !data[key][2];
      btn.onclick = () => {
        if (deck.classList.contains("busy")) return;
        $("library").close();
        selectClip(() => clip(key));
      };
      li.replaceChildren(btn);
    }
  })
  .catch(() => {
    $("charts").textContent = $("outcome").textContent = "Catalog unavailable";
  });
let userPoints = 0,
  modelPoints = 0;
$("round").onclick = async () => {
  const keys = Object.keys(catalog).filter((k) => catalog[k][2]);
  if (keys.length < 4) return;
  $("round").disabled = true;
  $("answers").replaceChildren();
  $("outcome").textContent = "Loading…";
  const answers = [];
  while (answers.length < 4)
    answers.push(keys.splice(Math.floor(Math.random() * keys.length), 1)[0]);
  const truth = choose(answers);
  try {
    audioPlayer.pause();
    const sound = await clip(truth);
    if (!$("quiz").open) return;
    $("mystery").src = sampleUrl(truth);
    $("mystery")
      .play()
      .catch(() => {});
    $("outcome").textContent = "";
    for (const key of answers) {
      const b = el("button", pretty(key));
      $("answers").append(b);
      b.onclick = async () => {
        $("answers")
          .querySelectorAll("button")
          .forEach((n) => (n.disabled = true));
        $("round").disabled = true;
        try {
          const result = await predict(sound);
          userPoints += Number(key === truth);
          modelPoints += Number(result.predicted_class === truth);
          $("outcome").textContent =
            "Answer · " +
            pretty(truth) +
            " — You chose " +
            pretty(key) +
            " · Model chose " +
            pretty(result.predicted_class);
          $("points").textContent =
            "You " + userPoints + " · Model " + modelPoints;
        } catch (e) {
          $("outcome").textContent = e.message;
        } finally {
          $("round").disabled = false;
        }
      };
    }
  } catch (e) {
    $("outcome").textContent = e.message;
  } finally {
    $("round").disabled = false;
  }
};
$("quiz").onclose = () => $("mystery").pause();
let latest, pinned;
function compare() {
  $("pair").replaceChildren(
    ...[pinned, latest].map((r, i) => {
      const box = el("article", "");
      box.append(el("h3", i ? "Current" : "Pinned"));
      if (!r) box.append(el("p", "No result"));
      else {
        box.append(
          el("p", r.name + " · " + r.model + " · " + r.seconds + " s"),
        );
        for (const item of r.top)
          box.append(
            el("div", pretty(item.label) + " " + percent(item.confidence)),
          );
      }
      return box;
    }),
  );
}
deck.addEventListener("clipchange", () => {
  latest = null;
  compare();
});
deck.addEventListener("prediction", ({ detail: d }) => {
  latest = {
    name: currentFile.name,
    model: d.hybrid_active ? "Hybrid" : "CNN",
    seconds: d.analyzed_duration_seconds.toFixed(2),
    top: d.top_predictions,
  };
  $("source-name").textContent = latest.name + " · " + latest.model;
  const pair = $("model-pair");
  pair.hidden = !(d.compactTop && d.hybrid_active);
  if (!pair.hidden) {
    pair.replaceChildren(
      ...[d.compactTop, d.top_predictions[0]].map((v, i) => {
        const item = el("div", "");
        item.append(
          el("small", i ? "Hybrid" : "Compact CNN"),
          el("strong", pretty(v.label) + " · " + percent(v.confidence)),
        );
        return item;
      }),
    );
  }
  $("events").textContent = !d.hybrid_active
    ? "Multi-sound detection requires YAMNet."
    : d.overlaps.length
      ? "Possible simultaneous sounds · " +
        d.overlaps
          .slice(0, 6)
          .map((o) => o.start + " s — " + o.labels.map(pretty).join(" + "))
          .join(" / ")
      : "No overlapping labels above the 40% frame threshold.";
  $("feedback").textContent = "";
  compare();
});
compare();
$("pin").onclick = () => {
  pinned = latest;
  compare();
  $("compare").showModal();
};
$("unpin").onclick = () => {
  pinned = null;
  compare();
};
$("pdf").onclick = () => window.print();
for (const id of ["correct", "wrong"])
  $(id).onclick = () => {
    if (!rows.length) {
      $("feedback").textContent =
        "History cleared. Analyze again to save feedback.";
      return;
    }
    rows[0][5] = id;
    $("feedback").textContent =
      "Marked " + id + " in session CSV. Model weights stay unchanged.";
  };
$("edit").onclick = () => {
  $("from").value = 0;
  $("to").value = audioPlayer.duration;
  $("cutError").textContent = "";
  $("trim").showModal();
};
$("cut").onsubmit = async (e) => {
  e.preventDefault();
  const start = +$("from").value,
    end = +$("to").value;
  if (end <= start || end > audioPlayer.duration + 0.001) {
    $("cutError").textContent = "Choose a valid range within the clip.";
    return;
  }
  try {
    const ac = new OfflineAudioContext(1, 1, 44100);
    const buf = await ac.decodeAudioData(await currentFile.arrayBuffer());
    const render = new OfflineAudioContext(
      1,
      Math.round((end - start) * 44100),
      44100,
    );
    const src = render.createBufferSource();
    src.buffer = buf;
    const filter = render.createBiquadFilter();
    filter.type = "highpass";
    filter.frequency.value = 100;
    if ($("filter").checked) src.connect(filter).connect(render.destination);
    else src.connect(render.destination);
    src.start(0, start);
    const out = await render.startRendering();
    const file = new File([encodeWav(out)], "edited.wav", {
      type: "audio/wav",
    });
    drawWaveform(out);
    showSelectedAudio(
      file,
      "Edited clip · " + out.duration.toFixed(2) + " seconds",
    );
    $("trim").close();
  } catch {
    $("cutError").textContent = "Unable to render this selection.";
  }
};

function spectrum(ctx, a) {
  const { width: w, height: h } = ctx.canvas;
  const bins = new Uint8Array(a.frequencyBinCount);
  a.getByteFrequencyData(bins);
  ctx.clearRect(0, 0, w, h);
  ctx.save();
  ctx.scale(w / 800, h / 300);
  for (let i = 0; i < 60; i++) {
    const x = 25 + i * 12.4,
      y = 263 - i * 0.5,
      v = 5 + bins[Math.floor((bins.length - 1) * ((i + 1) / 60) ** 2)] * 0.81;
    ctx.fillStyle = "hsl(" + (165 + i * 1.1) + " 86% 65%)";
    ctx.fillRect(x, y - v, 8, v);
    ctx.fillStyle = "#bafffa";
    ctx.beginPath();
    ctx.moveTo(x, y - v);
    ctx.lineTo(x + 4, y - v - 5);
    ctx.lineTo(x + 12, y - v - 5);
    ctx.lineTo(x + 8, y - v);
    ctx.fill();
    ctx.fillStyle = "#395fb8";
    ctx.beginPath();
    ctx.moveTo(x + 8, y - v);
    ctx.lineTo(x + 12, y - v - 5);
    ctx.lineTo(x + 12, y - 5);
    ctx.lineTo(x + 8, y);
    ctx.fill();
  }
  ctx.restore();
}
let playback, fft, animation;
function visualize() {
  cancelAnimationFrame(animation);
  if ($("spatial").ariaPressed !== "true" || audioPlayer.paused || !currentFile)
    return;
  if (!playback) {
    playback = new AudioContext();
    fft = playback.createAnalyser();
    playback
      .createMediaElementSource(audioPlayer)
      .connect(fft)
      .connect(playback.destination);
  }
  playback.resume();
  function frame() {
    if (audioPlayer.paused || !currentFile) return;
    spectrum(context, fft);
    animation = requestAnimationFrame(frame);
  }
  frame();
}
$("spatial").ariaPressed = "false";
$("spatial").onclick = () => {
  const on = $("spatial").ariaPressed !== "true";
  $("spatial").ariaPressed = String(on);
  $("spatial").textContent = on ? "3D on · play or record" : "3D spectrum";
  visualize();
  if (!on && currentFile && previewBuffer) drawWaveform(previewBuffer);
};
audioPlayer.addEventListener("play", visualize);
audioPlayer.addEventListener("pause", () => {
  if (currentFile && previewBuffer && !microphoneStream)
    drawWaveform(previewBuffer);
});
const scope = $("scope").getContext("2d");
let session;
function finishLive() {
  const s = session;
  session = null;
  if (s) {
    cancelAnimationFrame(s.frame);
    s.stream?.getTracks().forEach((t) => t.stop());
    if (s.node) s.node.onaudioprocess = null;
    s.ac?.close();
  }
  scope.clearRect(0, 0, 800, 300);
  $("listen").textContent = "Start listening";
  $("now").textContent = "Microphone off";
}
$("stream").onclose = finishLive;
window.addEventListener("pagehide", finishLive);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) finishLive();
});
$("listen").onclick = async () => {
  if (session) return finishLive();
  audioPlayer.pause();
  const s = (session = {});
  $("listen").textContent = "Stop listening";
  $("now").textContent = "Connecting…";
  try {
    const ac = (s.ac = new AudioContext());
    await ac.resume();
    if (session !== s) return;
    const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (session !== s) {
      mic.getTracks().forEach((t) => t.stop());
      return;
    }
    s.stream = mic;
    mic.getAudioTracks()[0].onended = finishLive;
    const a = ac.createAnalyser(),
      node = (s.node = ac.createScriptProcessor(4096, 1, 1));
    ac.createMediaStreamSource(mic)
      .connect(a)
      .connect(node)
      .connect(ac.destination);
    $("now").textContent = "Listening…";
    function paint() {
      spectrum(scope, a);
      s.frame = requestAnimationFrame(paint);
    }
    paint();
    let parts = [],
      waiting = false;
    node.onaudioprocess = async (e) => {
      if (session !== s) return;
      parts.push(e.inputBuffer.getChannelData(0).slice());
      if (parts.length * 4096 < ac.sampleRate * 2) return;
      const blocks = parts;
      parts = [];
      if (waiting) return;
      waiting = true;
      try {
        const buf = ac.createBuffer(1, blocks.length * 4096, ac.sampleRate);
        blocks.forEach((v, i) => buf.copyToChannel(v, 0, i * 4096));
        const d = await predict(encodeWav(buf));
        if (session === s)
          $("now").textContent =
            pretty(d.predicted_class) +
            " · " +
            percent(d.confidence) +
            (d.accepted ? " match" : " · uncertain");
      } catch {
        if (session === s)
          $("now").textContent = "Unable to analyze this segment";
      } finally {
        waiting = false;
      }
    };
  } catch {
    if (session === s) {
      finishLive();
      $("now").textContent = "Check microphone access and try again.";
    }
  }
};
const steps = [...document.querySelectorAll("#steps button")];
steps.forEach(
  (btn, i) =>
    (btn.onclick = () => {
      steps.forEach((b) => (b.ariaPressed = String(b === btn)));
      $("explain").textContent =
        "Illustration · " +
        [
          "A microphone samples the changing air pressure over time.",
          "A log-Mel spectrogram shows how energy in different frequency bands changes over time.",
          "The model ranks possible sounds. Similar scores make the top match less certain.",
        ][i];
      const c = $("lesson"),
        g = c.getContext("2d");
      g.clearRect(0, 0, 720, 210);
      g.fillStyle = "#62e7cd";
      if (!i)
        for (let x = 12; x < 709; x += 3) {
          const v =
            4 + 80 * Math.abs(Math.sin(x * 0.019) ** 3 * Math.cos(0.38 * x));
          g.fillRect(x, 105 - v, 2, v * 2);
        }
      if (i === 1)
        for (let x = 0; x < 90; x++)
          for (let y = 0; y < 26; y++) {
            g.fillStyle =
              "hsl(" +
              (232 - 75 * Math.sin(0.15 * x) ** 4) +
              " 80% " +
              (24 +
                42 *
                  Math.sin(0.15 * x) ** 4 *
                  Math.cos(y * 0.45 + x * 0.05) ** 2) +
              "%)";
            g.fillRect(x * 8, y * 8, 7, 7);
          }
      if (i === 2)
        ["Rain", "Wind", "Sea waves"].forEach((label, j) => {
          g.font = "24px Arial";
          g.fillText(label, 20, 53 + j * 60);
          g.fillRect(170, 34 + j * 60, [435, 215, 95][j], 22);
        });
      if (!reduced.matches)
        c.animate(
          [
            { opacity: 0.3, transform: "translateY(6px)" },
            { opacity: 1, transform: "none" },
          ],
          { duration: 350 },
        );
    }),
);
steps[0].click();
