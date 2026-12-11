import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY".split("");
const CONFIDENT = 0.80;
const HOLD_FRAMES = 12;
const SMOOTH_FRAMES = 8;
const CAL_SAMPLES = 80;

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];

const webcam_video = document.getElementById("webcam_video");
const hud_canvas = document.getElementById("hud_canvas");
const hud_context = hud_canvas.getContext("2d");
const typed_text_box = document.getElementById("typed_text_box");
const footer_status_text = document.getElementById("footer_status_text");
const calibrate_letter_select = document.getElementById("calibrate_letter_select");

for (const letter of LETTERS) {
  const option = document.createElement("option");
  option.value = letter;
  option.textContent = "Letter " + letter;
  calibrate_letter_select.appendChild(option);
}

let landmarker = null;
let status = "ready";
let mode = "run";
let hist = [];
let personal_samples = {};

let text = "";
let ai_text = "";
let last_added = null;
let cand = null;
let stable = 0;
let low = 0;

let target = LETTERS[Math.floor(Math.random() * LETTERS.length)];
let since = null;
let score = 0;

let cal_letter = null;
let cal_got = [];
let cal_tick = 0;

let latest_classes = LETTERS;
let latest_probs = null;
let last_send = 0;
let last_ts = -1;
let sending = false;

window.switchMode = function(new_mode) {
  if (new_mode === "run" || new_mode === "practice") {
    mode = new_mode;
    hist = [];
    document.getElementById("run_controls_row").hidden = mode !== "run";
    document.getElementById("practice_controls_row").hidden = mode !== "practice";
  }
};

window.addSpace = function() {
  text += " ";
  last_added = null;
  refreshTextBox();
};

window.deleteLastChar = function() {
  text = text.slice(0, -1);
  refreshTextBox();
};

window.clearAllText = function() {
  text = "";
  ai_text = "";
  last_added = null;
  refreshTextBox();
};

window.cleanTypedText = async function() {
  const response = await fetch("/api/clean", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const result = await response.json();
  ai_text = result.cleaned || "";
  refreshTextBox();
};

window.pickRandomTarget = function() {
  target = LETTERS[Math.floor(Math.random() * LETTERS.length)];
  since = null;
};

window.startCalibration = function() {
  const letter = calibrate_letter_select.value.toUpperCase();
  if (!LETTERS.includes(letter)) {
    return;
  }
  cal_letter = letter;
  cal_got = [];
  cal_tick = 0;
  hist = [];
  mode = "calibrate";
  document.getElementById("run_controls_row").hidden = true;
  document.getElementById("practice_controls_row").hidden = true;
};

function refreshTextBox() {
  typed_text_box.textContent = ai_text ? `${text}\nAI: ${ai_text}` : text;
}

function drawHand(landmarks, width, height) {
  const pts = landmarks.map((p) => [Math.round((1 - p.x) * width), Math.round(p.y * height)]);
  hud_context.strokeStyle = "#00ff00";
  hud_context.lineWidth = 2;
  for (const [a, b] of CONNECTIONS) {
    hud_context.beginPath();
    hud_context.moveTo(pts[a][0], pts[a][1]);
    hud_context.lineTo(pts[b][0], pts[b][1]);
    hud_context.stroke();
  }
  hud_context.fillStyle = "#ff0000";
  for (const pt of pts) {
    hud_context.beginPath();
    hud_context.arc(pt[0], pt[1], 4, 0, Math.PI * 2);
    hud_context.fill();
  }
}

function writeLines(lines, width, height) {
  let y = 35;
  hud_context.font = "bold 24px sans-serif";
  for (const line of lines) {
    hud_context.lineWidth = 5;
    hud_context.strokeStyle = "#000000";
    hud_context.strokeText(line, 10, y);
    hud_context.fillStyle = "#ffffff";
    hud_context.fillText(line, 10, y);
    y += 35;
  }
  hud_context.font = "bold 18px sans-serif";
  const footer_line = `[${mode}] ${status}`;
  hud_context.lineWidth = 4;
  hud_context.strokeStyle = "#000000";
  hud_context.strokeText(footer_line, 10, height - 15);
  hud_context.fillStyle = "#00ffff";
  hud_context.fillText(footer_line, 10, height - 15);
}

function avgProbs() {
  const num_classes = hist[0].length;
  const avg = new Array(num_classes).fill(0);
  for (const row of hist) {
    for (let i = 0; i < num_classes; i++) {
      avg[i] += row[i];
    }
  }
  for (let i = 0; i < num_classes; i++) {
    avg[i] /= hist.length;
    if (personal_samples[latest_classes[i]]) {
      avg[i] = Math.min(1.0, avg[i] + 0.08);
    }
  }
  let best_i = 0;
  for (let i = 1; i < avg.length; i++) {
    if (avg[i] > avg[best_i]) {
      best_i = i;
    }
  }
  return { letter: latest_classes[best_i], conf: avg[best_i], probs: avg };
}

function doRun(has_pts) {
  let seen = "-";

  if (!has_pts || hist.length === 0) {
    hist = [];
    cand = null;
    stable = 0;
    last_added = null;
  } else {
    const pred = avgProbs();
    const letter = pred.letter;
    const conf = pred.conf;
    seen = `${letter} ${Math.round(conf * 100)}%`;

    if (conf < 0.5) {
      low += 1;
    } else {
      low = 0;
    }
    if (low >= 4) {
      last_added = null;
    }

    if (conf >= CONFIDENT && hist.length >= 5 && letter !== last_added) {
      if (letter === cand) {
        stable += 1;
      } else {
        stable = 1;
      }
      cand = letter;
      if (stable >= HOLD_FRAMES) {
        text += letter;
        last_added = letter;
        stable = 0;
        refreshTextBox();
      }
    } else {
      if (letter !== cand) {
        stable = 0;
      }
      if (conf >= CONFIDENT) {
        cand = letter;
      } else {
        cand = null;
      }
    }
  }

  const bar = "#".repeat(stable) + ".".repeat(Math.max(0, HOLD_FRAMES - stable));
  return ["Seeing: " + seen, "[" + bar + "]", "Text: " + text, "AI: " + ai_text.slice(0, 60)];
}

function doPractice(has_pts) {
  let letter = null;
  let conf = 0.0;

  if (!has_pts || hist.length === 0) {
    hist = [];
  } else {
    const pred = avgProbs();
    letter = pred.letter;
    conf = pred.conf;
  }

  if (letter === target && conf >= 0.7) {
    if (since === null) {
      since = performance.now();
    }
    if (performance.now() - since > 1000) {
      score += 1;
      target = LETTERS[Math.floor(Math.random() * LETTERS.length)];
      since = null;
      hist = [];
    }
  } else {
    since = null;
  }

  return ["Sign the letter: " + target, `I see: ${letter || "-"} (${Math.round(conf * 100)}%)`, `Score: ${score}`];
}

function doCalibrate(has_pts) {
  if (!has_pts || !latest_probs) {
    return [`Calibrating ${cal_letter}`, "no hand in view!"];
  }

  const idx_target = latest_classes.indexOf(cal_letter);
  let best_i = 0;
  for (let i = 1; i < latest_probs.length; i++) {
    if (latest_probs[i] > latest_probs[best_i]) {
      best_i = i;
    }
  }
  const seen = latest_classes[best_i];
  const prob_target = idx_target >= 0 ? latest_probs[idx_target] : 0;

  let msg = "";
  if (prob_target >= 0.5) {
    cal_tick += 1;
    if (cal_tick % 2 === 0) {
      cal_got.push(prob_target);
    }
    msg = "good! move ur hand a tiny bit";
  } else {
    msg = `doesnt look like ${cal_letter}, model sees ${seen}`;
  }

  if (cal_got.length >= CAL_SAMPLES) {
    personal_samples[cal_letter] = cal_got.slice();
    status = `saved samples for ${cal_letter}!`;
    mode = "run";
    hist = [];
    document.getElementById("run_controls_row").hidden = false;
  }

  return [`Calibrating ${cal_letter}: ${cal_got.length}/${CAL_SAMPLES}`, msg];
}

async function sendLandmarks(landmarks, w, h) {
  if (sending) {
    return;
  }
  sending = true;
  try {
    const pts = landmarks.map((p) => [(1 - p.x) * w, p.y * h, p.z * w]);
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pts, w: 1, h: 1 })
    });
    const data = await res.json();
    if (data.classes && data.probs) {
      latest_classes = data.classes;
      latest_probs = data.probs;
      hist.push(data.probs);
      if (hist.length > SMOOTH_FRAMES) {
        hist.shift();
      }
    }
  } finally {
    sending = false;
  }
}

async function loop(timestamp) {
  const w = webcam_video.videoWidth || 640;
  const h = webcam_video.videoHeight || 480;
  if (hud_canvas.width !== w || hud_canvas.height !== h) {
    hud_canvas.width = w;
    hud_canvas.height = h;
  }

  hud_context.clearRect(0, 0, w, h);
  let has_pts = false;

  if (landmarker && webcam_video.readyState >= 2) {
    const now_ms = Math.max(Math.round(timestamp || performance.now()), last_ts + 1);
    last_ts = now_ms;
    const res = landmarker.detectForVideo(webcam_video, now_ms);
    if (res.landmarks && res.landmarks.length > 0) {
      has_pts = true;
      const lms = res.landmarks[0];
      drawHand(lms, w, h);
      if (now_ms - last_send > 60) {
        last_send = now_ms;
        sendLandmarks(lms, w, h);
      }
    }
  }

  let lines = [];
  if (mode === "run") {
    lines = doRun(has_pts);
  } else if (mode === "practice") {
    lines = doPractice(has_pts);
  } else {
    lines = doCalibrate(has_pts);
  }

  writeLines(lines, w, h);
  requestAnimationFrame(loop);
}

async function init() {
  const health_res = await fetch("/api/health");
  const health_data = await health_res.json();
  status = health_data.model_loaded ? "ready" : "no model_weights.npz found";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "CPU"
    },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.7,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });

  const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  webcam_video.srcObject = stream;
  webcam_video.addEventListener("loadeddata", () => {
    hud_canvas.width = webcam_video.videoWidth || 640;
    hud_canvas.height = webcam_video.videoHeight || 480;
    footer_status_text.textContent = "Webcam active.";
    requestAnimationFrame(loop);
  });
}

init().catch((err) => {
  footer_status_text.textContent = "Error: " + err.message;
});
