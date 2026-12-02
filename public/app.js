const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const labelEl = document.getElementById('label');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('startBtn');
const flipBtn = document.getElementById('flipBtn');
const speakToggle = document.getElementById('speakToggle');
const allToggle = document.getElementById('allToggle');

const MAX_SEND_WIDTH = 640;     // frames are downscaled to this width before upload
const JPEG_QUALITY = 0.7;       // smaller upload vs. detail
const DETECT_INTERVAL_MS = 250; // pause between a response and the next frame
const RETRY_DELAY_MS = 1500;    // wait after a failed request
const STABLE_FRAMES = 2;        // frames a label must persist before speaking
const REPEAT_AFTER_MS = 6000;   // re-announce the same thing after this long

let stream = null;
let facingMode = 'environment';
let running = false;

let candidate = '';
let candidateCount = 0;
let lastSpoken = '';
let lastSpokenAt = 0;

// Off-screen canvas used to grab frames from the video.
const grab = document.createElement('canvas');
const grabCtx = grab.getContext('2d');

function setStatus(text) {
  statusEl.textContent = text;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function speak(text) {
  if (!speakToggle.checked || !('speechSynthesis' in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 1;
  window.speechSynthesis.speak(utterance);
}

async function startCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

// ---- Talking to the server -------------------------------------------------

function captureFrame() {
  const scale = Math.min(1, MAX_SEND_WIDTH / video.videoWidth);
  grab.width = Math.round(video.videoWidth * scale);
  grab.height = Math.round(video.videoHeight * scale);
  grabCtx.drawImage(video, 0, 0, grab.width, grab.height);
  return new Promise((resolve) => grab.toBlob(resolve, 'image/jpeg', JPEG_QUALITY));
}

// Uploads one frame to the server and returns { width, height, ms, predictions }.
async function requestDetection() {
  const blob = await captureFrame();
  if (!blob) throw new Error('Could not capture a frame from the camera');

  const res = await fetch('/detect', {
    method: 'POST',
    headers: { 'Content-Type': 'image/jpeg' },
    body: blob,
  });

  if (!res.ok) {
    let message = `Server returned ${res.status}`;
    try {
      const body = await res.json();
      if (body.error) message = body.error;
    } catch {
      // response was not JSON; keep the generic message
    }
    throw new Error(message);
  }
  return res.json();
}

// ---- Drawing and speaking --------------------------------------------------

function drawDetections(predictions, sourceWidth) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // The server sees the downscaled frame, so scale boxes back to video size.
  const scale = canvas.width / sourceWidth;
  ctx.lineWidth = 3;
  ctx.font = '18px system-ui, sans-serif';
  for (const p of predictions) {
    const [bx, by, bw, bh] = p.bbox.map((v) => v * scale);
    ctx.strokeStyle = '#22c55e';
    ctx.strokeRect(bx, by, bw, bh);
    const text = `${p.class} ${Math.round(p.score * 100)}%`;
    const tw = ctx.measureText(text).width + 8;
    ctx.fillStyle = '#22c55e';
    ctx.fillRect(bx, Math.max(0, by - 24), tw, 24);
    ctx.fillStyle = '#000';
    ctx.fillText(text, bx + 4, Math.max(18, by - 6));
  }
}

function pickAnnouncement(predictions) {
  if (predictions.length === 0) return '';
  if (allToggle.checked) {
    return [...new Set(predictions.map((p) => p.class))].sort().join(', ');
  }
  // Otherwise, announce the largest object in view.
  const largest = predictions.reduce((a, b) =>
    a.bbox[2] * a.bbox[3] >= b.bbox[2] * b.bbox[3] ? a : b
  );
  return largest.class;
}

function handleAnnouncement(text) {
  labelEl.textContent = text;
  if (!text) {
    candidate = '';
    candidateCount = 0;
    return;
  }

  if (text === candidate) {
    candidateCount++;
  } else {
    candidate = text;
    candidateCount = 1;
  }

  const now = Date.now();
  const isNew = text !== lastSpoken;
  const dueForRepeat = now - lastSpokenAt > REPEAT_AFTER_MS;

  if (candidateCount >= STABLE_FRAMES && (isNew || dueForRepeat)) {
    speak(text);
    lastSpoken = text;
    lastSpokenAt = now;
  }
}

// ---- Main loop -------------------------------------------------------------
// Sends one frame, waits for the answer, then sends the next. Waiting for each
// response means the server is never flooded with frames.

async function detectLoop() {
  while (running) {
    let delay = DETECT_INTERVAL_MS;
    try {
      const result = await requestDetection();
      drawDetections(result.predictions, result.width);
      handleAnnouncement(pickAnnouncement(result.predictions));
      setStatus(`Detected on the server in ${result.ms} ms`);
    } catch (err) {
      console.error(err);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      setStatus(`Server problem: ${err.message}. Retrying...`);
      delay = RETRY_DELAY_MS;
    }
    await sleep(delay);
  }
}

startBtn.addEventListener('click', async () => {
  startBtn.disabled = true;
  try {
    setStatus('Starting camera...');
    await startCamera();
    flipBtn.disabled = false;
    startBtn.textContent = 'Running';
    setStatus('Point the camera at an object.');
    // Unlock speech inside the user gesture (required by some browsers).
    if ('speechSynthesis' in window) {
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(''));
    }
    running = true;
    detectLoop();
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message || err}`);
    startBtn.disabled = false;
  }
});

flipBtn.addEventListener('click', async () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  try {
    await startCamera();
  } catch (err) {
    setStatus(`Could not switch camera: ${err.message || err}`);
  }
});

speakToggle.addEventListener('change', () => {
  if (!speakToggle.checked) window.speechSynthesis.cancel();
});
