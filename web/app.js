"use strict";

const $ = (id) => document.getElementById(id);
const icons = {
  people:
    "M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0 M17 4a4 4 0 0 1 0 7.5 M22 21v-2a4 4 0 0 0-3-3.9",

  history: "M3 12a9 9 0 1 0 2.5-6.2L3 8m0-5v5h5m4-1v5l3 2",
  settings:
    "M9 4l1-2h4l1 2 2 1 2-.2 2 3.5-1.2 1.8v3.8l1.2 1.8-2 3.5-2-.2-2 1-1 2h-4l-1-2-2-1-2 .2-2-3.5 1.2-1.8V10L3 8.3l2-3.5 2 .2z M15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0",
  file: "M6 2h8l5 5v13a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2ZM14 2v6h5M8 13h7m-7 4h5",
  mic: "M9 6a3 3 0 1 1 6 0v6a3 3 0 1 1-6 0z M5 11v1a7 7 0 0 0 14 0v-1M12 19v3m-3 0h6",
  upload: "M12 16V3m-6 6 6-6 6 6M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4",
  folder: "M3 19V5c0-1 .5-2 2-2h5l3 4h6q2 0 2 2v2M3 19l3-8h16l-3 9H4Z",
  play: "M21 12A9 9 0 1 1 3 12a9 9 0 1 1 18 0M10 8.5l5.5 3.5-5.5 3.5z",
  globe: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M3 12h18M12 3q-8 9 0 18 8-9 0-18",
  down: "M6 9l6 6 6-6",
  align: "M4 6h16M4 10h12M4 14h16M4 18h9",
  shield: "M12 2q4 3 8 3v6q0 7-8 11-8-4-8-11V5q4 0 8-3ZM8.5 12l2.5 2.5 5-5",
  x: "M6 6l12 12M6 18L18 6",
  plus: "M12 5v14M5 12h14",
  audio: "M3 10v4m4-7v10m5-15v20m5-17v14m4-9v4",
  copy: "M8 8h13v13H8zM15 5V3H3v12h2",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
  delete: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
};
icons.wave = icons.audio;
function icon(node, key) {
  node.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
    icons[key] +
    '"/></svg>';
}
document
  .querySelectorAll("[data-icon]")
  .forEach((el) => icon(el, el.dataset.icon));
for (let i = -43; i <= 43; i++) {
  const dist = Math.abs(i);
  const env = Math.exp(-Math.pow((dist - 18) / 11, 2));
  const h =
    2.8 +
    (9 + env * 68) *
      (0.16 +
        0.84 *
          Math.pow(Math.sin(i * 0.31 + 0.2) * Math.cos(i * 0.56 + 0.3), 2)) +
    (i % 6 === 0 ? 12 * env : 0);
  const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  Object.entries({
    x: 213 + i * 5,
    y: 52 - h / 2,
    rx: 1.6,
    width: 3.2,
    height: h,
    fill: "currentColor",
    opacity: Math.min(0.9, 0.15 + env * 0.77) * (1 - dist / 62),
  }).forEach(([k, v]) => bar.setAttribute(k, v));
  $("bars").append(bar);
}

let file = null,
  objectUrl = "",
  active = null,
  busy = false,
  recorder = null,
  timer,
  toastTimer;
const visible = (id, on) => {
  $(id).hidden = !on;
};
const showError = (msg) => {
  $("notice").textContent = msg;
  visible("notice", !!msg);
};
function toast(msg) {
  $("toast").textContent = msg;
  visible("toast", true);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => visible("toast", false), 2600);
}
function clock(s, long = false, separator = ".") {
  const ms = Math.round(s * 1000);
  const two = (n) => String(n).padStart(2, "0");
  const h = Math.floor(ms / 3600000);
  const time =
    two(Math.floor(ms / 60000) % 60) + ":" + two(Math.floor(ms / 1000) % 60);
  return (
    (long || h ? two(h) + ":" : "") +
    time +
    (long ? separator + String(ms % 1000).padStart(3, "0") : "")
  );
}
function element(tag, txt, cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function switchTab(mic, live = false) {
  if (busy || recorder) return;
  showError("");
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  file = null;
  objectUrl = "";
  for (const id of ["player", "playback"]) {
    $(id).pause();
    $(id).removeAttribute("src");
    $(id).load();
  }
  for (const [key, pressed] of [
    ["tabLive", live],
    ["tabFile", !mic && !live],
    ["tabMic", mic],
  ]) {
    $(key).classList.toggle("active", pressed);
    $(key).setAttribute("aria-pressed", pressed);
  }
  $("upload").value = "";
  visible("chosen", false);
  visible("submit", false);
  visible("drop", !mic && !live);
  visible("live", live);
  $("speakers").closest("label").hidden = live;
  $("stamp").closest("label").hidden = live;
  visible("mic", mic);
}
function selectFile(input) {
  if (!input || busy || recorder) return;
  if (!input.size || input.size > 1024 ** 3)
    return showError("1 GB 以下の空でないファイルを選んでください。");
  switchTab(false);
  file = input;
  objectUrl = URL.createObjectURL(file);
  $("player").src = objectUrl;
  $("fileName").textContent = file.name;
  $("fileInfo").textContent = (file.size / 1048576).toFixed(2) + " MB";
  visible("drop", false);
  visible("chosen", true);
  visible("submit", true);
}
$("player").onloadedmetadata = () => {
  if (file && Number.isFinite($("player").duration))
    $("fileInfo").textContent =
      clock($("player").duration) +
      "  ·  " +
      (file.size / 1048576).toFixed(2) +
      " MB";
};
$("tabFile").onclick = () => switchTab(false);
$("tabLive").onclick = () => switchTab(false, true);
$("tabMic").onclick = () => switchTab(true);
$("browse").onclick = () => $("upload").click();
$("upload").onchange = () => selectFile($("upload").files[0]);
$("remove").onclick = () => switchTab(false);
$("sample").onclick = async () => {
  $("sample").disabled = true;
  try {
    const response = await fetch("/example.wav");
    if (!response.ok) throw Error();
    const input = new File([await response.blob()], "日本語サンプル.wav", {
      type: "audio/wav",
    });
    if (!file && !recorder) selectFile(input);
  } catch {
    showError("サンプル音声を開けません。音声ファイルを選んでください。");
  } finally {
    $("sample").disabled = false;
  }
};
window.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy && !recorder && !$("drop").hidden) $("drop").classList.add("drag");
});
window.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) $("drop").classList.remove("drag");
});
window.addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").classList.remove("drag");
  if (!$("form").hidden && !busy && !recorder) {
    if (event.dataTransfer.files.length !== 1)
      return showError("ファイルを1つずつ追加してください。");
    selectFile(event.dataTransfer.files[0]);
  }
});

function lock(state) {
  busy = state;
  for (const id of [
    "tabLive",
    "tabMic",
    "tabFile",
    "remove",
    "lang",
    "style",
    "speakers",
    "stamp",
    "historyBtn",
    "sample",
    "browse",
    "start",
  ]) {
    $(id).disabled = state;
  }
}
function resetMic() {
  clearInterval(timer);
  $("mic").classList.remove("recording");
  $("micTitle").textContent = "マイクで録音";
  $("record").textContent = "録音を開始";
  $("duration").textContent = "00:00";
  recorder = null;
  lock(false);
}
$("record").onclick = async () => {
  if (recorder) {
    if (recorder.state === "recording") recorder.stop();
    return;
  }
  showError("");
  let stream;
  lock(true);
  $("record").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const rec = new MediaRecorder(stream);
    recorder = rec;
    rec.ondataavailable = (e) => {
      if (e.data.size) chunks.push(e.data);
    };
    rec.onstop = () => {
      stream.getTracks().forEach((track) => track.stop());
      const mime = rec.mimeType;
      const ext = mime.includes("mp4") ? "m4a" : "webm";
      resetMic();
      if (!chunks.length) return showError("音声を録音できませんでした。");
      selectFile(
        new File(
          chunks,
          ["録音", new Date().toLocaleTimeString("ja-JP")].join("_") +
            "." +
            ext,
          { type: mime },
        ),
      );
    };
    rec.start(1000);
    const start = Date.now();
    $("mic").classList.add("recording");
    $("micTitle").textContent = "録音中";
    $("record").textContent = "録音を停止";
    timer = setInterval(() => {
      const s = (Date.now() - start) / 1000;
      $("duration").textContent = clock(s);
      if (s >= 7200 && rec.state === "recording") rec.stop();
    }, 400);
  } catch {
    if (stream) stream.getTracks().forEach((track) => track.stop());
    resetMic();
    showError(
      "マイクを使用できません。ブラウザとMacのマイク設定を確認してください。",
    );
  } finally {
    $("record").disabled = false;
  }
};
window.addEventListener("pagehide", () =>
  recorder?.stream.getTracks().forEach((track) => track.stop()),
);

async function pcm(input) {
  // decodeAudioData resamples directly to the context rate, including stereo recordings.
  const duration = $("player").duration;
  if (Number.isFinite(duration) && duration > 7200) throw Error("duration");
  const data = await input.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, 16000);
  let audio;
  try {
    audio = await ctx.decodeAudioData(data);
  } catch (e) {
    if (input.name?.toLowerCase().endsWith(".qta")) throw Error("memo");
    throw e;
  }
  if (audio.length < 320 || audio.length > 7200 * 16000)
    throw Error("duration");
  if (audio.numberOfChannels === 1) {
    const track = audio.getChannelData(0);
    for (let i = 0; i < track.length; i++)
      track[i] = Math.min(1, Math.max(-1, track[i]));
    return track;
  }
  const mono = new Float32Array(audio.length);
  for (let channel = 0; channel < audio.numberOfChannels; channel++) {
    const values = audio.getChannelData(channel);
    for (let i = 0; i < mono.length; i++)
      mono[i] += values[i] / audio.numberOfChannels;
  }
  for (let i = 0; i < mono.length; i++)
    mono[i] = Math.min(1, Math.max(-1, mono[i]));
  return mono;
}
function speakerPicker(task, cue) {
  const select = element("select", undefined, "speakerPick");
  select.setAttribute("aria-label", "発言の話者 " + clock(cue.start_ms / 1000));
  for (const id of [1, 2, 3, 4, 0]) {
    const option = element("option", Transcript.label(task, id));
    option.value = String(id);
    select.append(option);
  }
  select.value = String(cue.speaker);
  select.dataset.speaker = select.value;
  select.onchange = () => {
    cue.speaker = Number(select.value);
    select.dataset.speaker = select.value;
    updateNames(task);
    save();
  };
  return select;
}

function updateNames(task) {
  const count = new Set(task.cues.map((c) => c.speaker).filter(Boolean)).size;
  $("detected").textContent = count
    ? count + "人に割り当て"
    : "話者を特定できませんでした";
  for (const field of $("names").querySelectorAll("input")) {
    const id = Number(field.dataset.speaker);
    field.closest("label").classList.toggle(
      "inUse",
      task.cues.some((c) => c.speaker === id),
    );
  }
}

function setupNames(task) {
  visible("speakersPanel", !!task.names);
  $("names").replaceChildren();
  if (!task.names) return;
  for (let id = 1; id <= 4; id++) {
    const label = element("label", undefined, "speakerLabel");
    label.dataset.speaker = String(id);
    label.append(element("span", Transcript.defaults[id]));
    const input = element("input");
    input.maxLength = 36;
    input.placeholder = "名前を入力";
    input.autocomplete = "off";
    input.dataset.speaker = String(id);
    input.value = task.names[id];
    input.oninput = () => {
      // Only the name changes. The original speaker key never depends on its display text.
      task.names[id] = input.value;
      for (const select of $("editor").querySelectorAll("select.speakerPick")) {
        select.options[id - 1].textContent = Transcript.label(task, id);
      }
      save();
    };
    input.onchange = () => {
      input.value = task.names[id].trim();
      task.names[id] = input.value;
      save();
    };
    label.append(input);
    $("names").append(label);
  }
  updateNames(task);
}

function finish(task) {
  active = task;
  if (active.url) $("playback").src = active.url;
  visible("playback", !!active.url);
  visible("again", !!active.url);
  visible("form", false);
  visible("results", true);
  visible("newBtn", true);
  $("sub").textContent = task.names
    ? "話者ごとに名前を付けて、要約用のテキストをコピーできます。"
    : "本文をクリックして編集できます。";
  $("resultName").textContent = task.name;
  $("resultInfo").textContent =
    clock(task.seconds) +
    "  ·  " +
    (task.lang === "ja" ? "日本語" : "自動判定") +
    "  ·  処理時間 " +
    (task.ms / 1000).toFixed(2) +
    " 秒";
  if (task.style)
    $("resultInfo").textContent +=
      task.style === "clean" ? "  ·  フィラー除去あり" : "  ·  そのまま";
  setupNames(task);
  $("editor").replaceChildren();
  if (!task.cues.length)
    $("editor").append(element("p", "音声から発話を検出できませんでした。"));
  task.cues.forEach((cue) => appendCue(task, cue));
  refreshCount();
  window.scrollTo(0, 0);
}

function appendCue(task, cue) {
  const line = element("div", undefined, "cue");
  if (task.stamp && Number.isFinite(cue.start_ms)) {
    const time = element(
      active.url ? "button" : "span",
      clock(cue.start_ms / 1000),
      "time",
    );
    if (active.url)
      time.onclick = () => {
        $("playback").currentTime = cue.start_ms / 1000;
        $("playback")
          .play()
          .catch(() => toast("ブラウザで音声を再生できませんでした。"));
      };
    line.append(time);
  }
  if (task.names) line.append(speakerPicker(task, cue));
  const field = element("div", cue.text);
  field.contentEditable = "plaintext-only";
  field.setAttribute("aria-label", "本文 " + clock(cue.start_ms / 1000));
  field.setAttribute("role", "textbox");
  field.spellcheck = false;
  field.oninput = () => {
    cue.text = field.innerText;
    refreshCount();
    save();
  };
  line.append(field);
  $("editor").append(line);
}
function plainText() {
  return Transcript.text(active);
}
function refreshCount() {
  $("count").textContent =
    Array.from(plainText()).length.toLocaleString("ja") + " 文字";
  $("saved").textContent = $("remember").checked
    ? "このブラウザに保存"
    : "このタブのみに保存";
}
$("start").onclick = async () => {
  if (!file || busy) return;
  lock(true);
  showError("");
  visible("start", false);
  visible("busy", true);
  $("player").pause();
  $("progress").textContent = "音声を準備しています…";
  let interval;
  try {
    const speakers = $("speakers").value === "auto";
    const style = $("style").checked ? "clean" : "verbatim";
    const data = await pcm(file);
    const begin = Date.now();
    const update = () => {
      $("progress").textContent =
        (speakers ? "話者分離・文字起こし中　" : "文字起こし中　") +
        clock((Date.now() - begin) / 1000);
    };
    update();
    interval = setInterval(update, 500);
    const res = await fetch("/transcribe", {
      method: "POST",
      body: data,
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Language": $("lang").value,
        "X-Style": style,
        "X-Speakers": speakers ? "auto" : "off",
      },
    });
    if (!res.ok) throw Error(await res.text());
    const result = await res.json();
    if (!result.complete || result.backend !== "metal")
      throw Error("recognition");
    if (speakers && !Array.isArray(result.speaker_turns))
      throw Error("diarization");
    const task = {
      name: file.name,
      id: crypto.randomUUID(),
      created: Date.now(),
      seconds: result.audio_seconds,
      lang: $("lang").value,
      stamp: $("stamp").checked,
      ms: result.timings.run_ms + (result.diarize_ms || 0),
      names: speakers ? ["", "", "", "", ""] : null,
      style,
      url: objectUrl,
      cues: result.text ? Transcript.makeCues(result) : [],
    };
    items.unshift(task);
    items = items.slice(0, 20);
    finish(task);
    save();
  } catch (error) {
    const reasons = {
      diarization:
        "話者分離を実行できませんでした。モデルを確認するか、話者分離をオフにして再試行してください。",
      pressure:
        "メモリに余裕がないため中断しました。他のアプリを閉じてからサーバーを再起動してください。",
      memo: "ボイスメモで対象を選び、Finderにドラッグして書き出したM4Aファイルをここに追加してください。",
      duration: "音声の長さは0.02秒から2時間までです。",
      recognition:
        "認識を完了できませんでした。音声を確認して再度お試しください。",
      busy: "別の文字起こしが進行中です。完了後に再度お試しください。",
    };
    showError(
      reasons[error.message] ||
        (error.name === "TypeError"
          ? "このMacの認識エンジンに接続できません。サーバーの起動状態を確認してください。"
          : "音声を読み込めません。ブラウザで再生できる音声ファイルを選んでください。"),
    );
  } finally {
    clearInterval(interval);
    lock(false);
    visible("busy", false);
    visible("start", true);
  }
};

$("again").onclick = () => {
  $("playback").pause();
  visible("results", false);
  visible("form", true);
  visible("newBtn", false);
  $("sub").textContent = "音声や動画から、テキストや字幕を作成できます。";
};
$("newBtn").onclick = () => {
  $("again").onclick();
  switchTab(false);
  active = null;
  for (const item of items) item.url = "";
  $("browse").focus();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(plainText());
    toast("テキストをコピーしました");
  } catch {
    toast("コピーできません。本文を選択してコピーしてください。");
  }
};
const storageKey = "koe-asr.history.1";
let items = [];
try {
  const saved = localStorage.getItem(storageKey);
  if (saved) {
    const list = JSON.parse(saved);
    if (Array.isArray(list)) {
      items = list
        .filter(
          (item) =>
            typeof item?.name === "string" &&
            (!item.names ||
              (Array.isArray(item.names) &&
                item.names.length === 5 &&
                item.names.every(
                  (name) => typeof name === "string" && name.length <= 36,
                ))) &&
            Array.isArray(item.cues) &&
            item.cues.every(
              (c) =>
                (!item.names ||
                  (Number.isInteger(c?.speaker) &&
                    c.speaker >= 0 &&
                    c.speaker <= 4)) &&
                typeof c?.text === "string" &&
                Number.isFinite(c.start_ms) &&
                Number.isFinite(c.end_ms),
            ),
        )
        .slice(0, 20)
        .map((item) => ({ ...item, url: "" }));
      $("remember").checked = true;
    }
  }
} catch {
  toast("保存した履歴を開けません。");
}
function save() {
  try {
    if ($("remember").checked) {
      const history = items.map(({ url, ...record }) => record);
      localStorage.setItem(storageKey, JSON.stringify(history));
    } else localStorage.removeItem(storageKey);
  } catch {
    $("remember").checked = false;
    toast("保存容量が足りないため、履歴をこのタブだけに保持します。");
  }
  if (active) refreshCount();
}
$("remember").onchange = save;
function history() {
  $("recent").replaceChildren();
  if (!items.length)
    $("recent").append(element("p", "文字起こしの履歴はまだありません。"));
  visible("clearHistory", items.length > 0);
  for (const item of items) {
    const row = element("div", undefined, "entry");
    const link = element("button", item.name);
    link.append(
      element(
        "small",
        new Date(item.created).toLocaleString("ja-JP") +
          " · " +
          clock(item.seconds),
      ),
    );
    link.onclick = () => {
      $("history").close();
      if (active?.id === item.id && !$("results").hidden) return;
      showError("");
      switchTab(false);
      items.forEach((it) => (it.url = ""));
      finish(item);
    };
    const remove = element("button", undefined, "icon");
    remove.setAttribute("aria-label", item.name + " を削除");
    icon(remove, "delete");
    remove.onclick = () => {
      items = items.filter((row) => row.id !== item.id);
      save();
      history();
    };
    row.append(link, remove);
    $("recent").append(row);
  }
}
$("clearHistory").onclick = () => {
  if (confirm("履歴をすべて削除しますか？")) {
    items = [];
    save();
    history();
  }
};
$("historyBtn").onclick = () => {
  history();
  $("history").showModal();
};
$("settingsBtn").onclick = () => $("settings").showModal();
document
  .querySelectorAll("[data-close]")
  .forEach(
    (button) => (button.onclick = () => button.closest("dialog").close()),
  );
document.querySelectorAll("dialog").forEach((modal) =>
  modal.addEventListener("click", (e) => {
    if (e.target === modal) {
      const b = modal.getBoundingClientRect();
      if (
        e.clientX < b.left ||
        e.clientX > b.right ||
        e.clientY < b.top ||
        e.clientY > b.bottom
      )
        modal.close();
    }
  }),
);
function subtitle(vtt) {
  let body = vtt ? "WEBVTT\n\n" : "",
    index = 0;
  for (const cue of active.cues) {
    if (!cue.text.trim()) continue;
    const prefix = active.names
      ? Transcript.label(active, cue.speaker) + "："
      : "";
    const label = (prefix + cue.text)
      .trim()
      .replace(/[\n\r]+/g, " ")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
    if (!label) continue;
    const time = (ms) => clock(ms / 1000, true, vtt ? "." : ",");
    if (!vtt) body += ++index + "\n";
    body +=
      time(cue.start_ms) + " --> " + time(cue.end_ms) + "\n" + label + "\n\n";
  }
  return body;
}
$("export").onclick = () => {
  const group = $("exports");
  group.replaceChildren();
  for (const [ext, name] of Object.entries({
    txt: "テキスト",
    srt: "SubRip 字幕",
    vtt: "WebVTT 字幕",
    json: "JSON データ",
  })) {
    const btn = element("button", name);
    btn.append(element("small", "." + ext));
    btn.onclick = () => {
      const value =
        ext === "txt"
          ? plainText()
          : ext === "json"
            ? JSON.stringify(
                {
                  name: active.name,
                  seconds: active.seconds,
                  text: plainText(),
                  segments: Transcript.segments(active),
                  style: active.style,
                  speakers: active.names
                    ? active.names
                        .slice(1)
                        .map((_, i) => ({
                          id: i + 1,
                          name: Transcript.label(active, i + 1),
                        }))
                        .filter((s) =>
                          active.cues.some((c) => c.speaker === s.id),
                        )
                    : undefined,
                },
                null,
                2,
              )
            : subtitle(ext === "vtt");
      const link = element("a");
      link.href = URL.createObjectURL(
        new Blob([value], { type: "text/plain;charset=utf-8" }),
      );
      link.download = active.name.replace(/\.[^.]+$/, "") + "." + ext;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
      $("formats").close();
    };
    group.append(btn);
  }
  $("formats").showModal();
};

const theme = $("theme");
try { theme.value = localStorage.getItem("koe-asr.theme") || "system"; } catch {}
function applyTheme() {
  document.documentElement.dataset.theme = theme.value;
}
theme.onchange = () => {
  applyTheme();
  try { localStorage.setItem("koe-asr.theme", theme.value); } catch {}
};
applyTheme();
fetch("/example.wav").then(response => {
  visible("sample", response.ok);
}).catch(() => {});
fetch("/health").then(response => response.json()).then(info => {
  if (!info.diarization) {
    $("speakers").value = "off";
    $("speakers").querySelector('[value="auto"]').disabled = true;
  }
}).catch(() => {});

function meter(level) {
  const canvas = $("level");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = getComputedStyle(canvas).color;
  for (let i = 0; i < 25; i++) {
    const height = 4 + Math.min(50, level * 420) * (1 - Math.abs(i - 12) / 16);
    ctx.fillRect(i * 12 + 3, 28 - height / 2, 6, height);
  }
}

$("listen").onclick = async () => {
  if (busy) return;
  lock(true);
  showError("");
  $("listen").disabled = true;
  let stream, context, node;
  function release() {
    stream?.getTracks().forEach((track) => track.stop());
    node?.disconnect();
    context?.close();
    window.removeEventListener("pagehide", release);
  }
  try {
    context = new AudioContext({ sampleRate: 16000 });
    await context.resume();
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    await context.audioWorklet.addModule("/capture.js");
    node = new AudioWorkletNode(context, "capture");
    const task = {
      id: crypto.randomUUID(), created: Date.now(), name: "リアルタイム",
      lang: $("lang").value, style: $("style").checked ? "clean" : "verbatim",
      stamp: true, names: null, url: "", cues: [], seconds: 0, ms: 0,
    };
    items.unshift(task);
    items = items.slice(0, 20);
    finish(task);
    $("editor").replaceChildren();
    $("results").classList.add("streaming");
    $("live").classList.add("running");
    visible("form", true);
    visible("newBtn", false);
    visible("listen", false);
    visible("pauseLive", true);
    visible("stopLive", true);
    $("sub").textContent = "発話が途切れると、ここに本文が追加されます。";
    const session = new LiveSession(task.lang, task.style, (cue, ms) => {
      task.cues.push(cue);
      task.ms += ms;
      appendCue(task, cue);
      save();
      if (!$("editor").contains(document.activeElement))
        $("editor").scrollTo({ top: $("editor").scrollHeight, behavior: "smooth" });
    }, (ms) => showError(clock(ms / 1000) + " の音声を認識できませんでした。"));
    let paused = false;
    let stopping = false;
    $("pauseLive").onclick = () => {
      paused = !paused;
      $("pauseLive").disabled = true;
      node.port.postMessage(paused ? "pause" : "resume");
    };
    $("stopLive").onclick = () => {
      if (stopping) return;
      stopping = true;
      $("pauseLive").disabled = $("stopLive").disabled = true;
      $("stopLive").textContent = "変換中…";
      node.port.postMessage("stop");
    };
    stream.getAudioTracks()[0].onended = $("stopLive").onclick;
    window.addEventListener("pagehide", release);
    node.port.onmessage = async ({ data }) => {
      if (typeof data !== "string") {
        const level = session.push(data);
        task.seconds = session.offset / 16000;
        if (session.offset % 1600 === 0) {
          meter(level);
          $("elapsed").textContent = clock(task.seconds);
          $("resultInfo").textContent = clock(task.seconds);
        }
        return;
      }
      meter(0);
      if (data === "pause") session.flush();
      if (data !== "stop") {
        $("pauseLive").textContent = paused ? "再開" : "一時停止";
        $("pauseLive").disabled = stopping;
        return;
      }
      release();
      await session.flush();
      $("live").classList.remove("running");
      $("results").classList.remove("streaming");
      visible("pauseLive", false);
      visible("stopLive", false);
      visible("listen", true);
      $("stopLive").textContent = "停止して終了";
      $("pauseLive").textContent = "一時停止";
      $("elapsed").textContent = "00:00";
      $("pauseLive").disabled = $("stopLive").disabled = false;
      lock(false);
      finish(task);
      save();
    };
    context.createMediaStreamSource(stream).connect(node).connect(context.destination);
  } catch {
    release();
    lock(false);
    showError("マイクの許可とブラウザの AudioWorklet 対応を確認してください。");
  } finally {
    $("listen").disabled = false;
  }
};
