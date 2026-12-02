// Object Speaker server.
//  - Serves the web page from /public
//  - Runs object detection on frames the browser uploads to POST /detect
//
// Setup:  npm install
// Run:    node server.js  ->  http://localhost:3000
const http = require('http');
const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const cocoSsd = require('@tensorflow-models/coco-ssd');

const PORT = process.env.PORT || 3000;
const PUBLIC_DIR = path.join(__dirname, 'public');
const MAX_BODY_BYTES = 2 * 1024 * 1024; // reject uploads larger than 2 MB
const MIN_SCORE = 0.6;                  // drop low-confidence detections

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

// ---- Model -----------------------------------------------------------------

let model = null;
let busy = false; // only one frame is processed at a time

// TensorFlow.js without native code, so it installs on any OS and Node version.
// Tries the faster WASM backend first and falls back to plain JS (cpu).
async function loadModel() {
  for (const backend of ['wasm', 'cpu']) {
    try {
      if (backend === 'wasm') require('@tensorflow/tfjs-backend-wasm');
      if (!(await tf.setBackend(backend))) throw new Error('backend not available');
      await tf.ready();
      const m = await cocoSsd.load();
      // Warm-up run: surfaces backend problems now and speeds up the first real frame.
      const blank = tf.zeros([300, 300, 3], 'int32');
      try {
        await m.detect(blank);
      } finally {
        blank.dispose();
      }
      console.log(`Model ready (${backend} backend).`);
      return m;
    } catch (err) {
      console.warn(`The ${backend} backend failed: ${err.message}`);
    }
  }
  throw new Error('No usable TensorFlow.js backend');
}

// JPEG bytes -> int32 tensor of shape [height, width, 3] (pure JS decoding).
function decodeJpeg(buffer) {
  const { width, height, data } = jpeg.decode(buffer, {
    useTArray: true,
    formatAsRGBA: false,
    maxResolutionInMP: 4,
  });
  return tf.tensor3d(data, [height, width, 3], 'int32');
}

console.log('Loading detection model (needs internet the first time)...');
loadModel()
  .then((m) => {
    model = m;
  })
  .catch((err) => {
    console.error('Failed to load the model:', err);
    process.exit(1);
  });

// ---- Helpers ---------------------------------------------------------------

function sendJson(res, status, body) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(JSON.stringify(body));
}

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooBig = false;
    req.on('data', (chunk) => {
      if (tooBig) return;
      size += chunk.length;
      if (size > limit) {
        tooBig = true;
        chunks.length = 0;
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (tooBig) {
        reject(Object.assign(new Error('Image too large'), { status: 413 }));
      } else {
        resolve(Buffer.concat(chunks));
      }
    });
    req.on('error', reject);
  });
}

// ---- POST /detect ----------------------------------------------------------
// Body: a JPEG image.
// Response: { width, height, ms, predictions: [{ class, score, bbox: [x, y, w, h] }] }
// bbox values are in pixels of the uploaded image (width x height).

async function handleDetect(req, res) {
  let body;
  try {
    body = await readBody(req, MAX_BODY_BYTES);
  } catch (err) {
    return sendJson(res, err.status || 400, { error: err.message });
  }

  if (!model) return sendJson(res, 503, { error: 'Model is still loading on the server' });
  if (busy) return sendJson(res, 429, { error: 'Server is busy with another frame' });
  if (body.length === 0) return sendJson(res, 400, { error: 'Empty request body' });

  busy = true;
  let tensor;
  try {
    try {
      tensor = decodeJpeg(body);
    } catch {
      return sendJson(res, 400, { error: 'Could not decode image (JPEG expected)' });
    }

    const [height, width] = tensor.shape;
    const started = Date.now();
    const found = await model.detect(tensor);
    const predictions = found
      .filter((p) => p.score >= MIN_SCORE)
      .map((p) => ({ class: p.class, score: p.score, bbox: p.bbox }));

    sendJson(res, 200, { width, height, ms: Date.now() - started, predictions });
  } catch (err) {
    console.error('Detection failed:', err);
    sendJson(res, 500, { error: 'Detection failed on the server' });
  } finally {
    if (tensor) tensor.dispose();
    busy = false;
  }
}

// ---- Static files ----------------------------------------------------------

function serveStatic(req, res, urlPath) {
  const requested = urlPath === '/' ? '/index.html' : urlPath;

  // Resolve and make sure the file stays inside /public (blocks ../ traversal).
  const filePath = path.normalize(path.join(PUBLIC_DIR, requested));
  if (!filePath.startsWith(PUBLIC_DIR + path.sep)) {
    res.writeHead(403);
    return res.end('Forbidden');
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      return res.end('Not found');
    }
    const type = MIME_TYPES[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
    res.writeHead(200, { 'Content-Type': type });
    res.end(req.method === 'HEAD' ? undefined : data);
  });
}

// ---- Server ----------------------------------------------------------------

const server = http.createServer((req, res) => {
  let urlPath;
  try {
    urlPath = decodeURIComponent(req.url.split('?')[0]);
  } catch {
    res.writeHead(400);
    return res.end('Bad request');
  }

  if (urlPath === '/detect') {
    if (req.method !== 'POST') {
      res.writeHead(405, { Allow: 'POST' });
      return res.end();
    }
    return handleDetect(req, res);
  }

  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { Allow: 'GET, HEAD' });
    return res.end();
  }
  serveStatic(req, res, urlPath);
});

server.listen(PORT, () => {
  console.log(`Object Speaker running at http://localhost:${PORT}`);
});
