// ============================================================
//  Chicken Beauty Judge — app.js
//  Ghirlanda, Jansson & Enquist (2002) peak-shift simulator
//  All face processing is local; nothing is ever uploaded.
// ============================================================

'use strict';

// ─── Configuration ────────────────────────────────────────────────────────────

// face-api.js model weights, served from jsDelivr (GitHub mirror of the repo)
const MODEL_URL =
  'https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@0.22.2/weights';

// face-api.js detector options — lower inputSize = faster, less accurate
const DETECTOR_OPTIONS = new faceapi.TinyFaceDetectorOptions({
  inputSize: 416,
  scoreThreshold: 0.45,
});

// ─── Peak-Shift Scoring Module ────────────────────────────────────────────────
//
//  SCIENTIFIC BACKGROUND
//  ─────────────────────
//  In Ghirlanda et al. (2002), chickens trained to discriminate an average male
//  face from an average female face showed "peak shift": they pecked MOST at the
//  most exaggerated female face — one that was MORE feminine than any training
//  exemplar.  Peak shift is a general property of nervous-system generalisation
//  first described by Hanson (1959).  It means the organism's response curve
//  does not peak AT the rewarded training stimulus; it OVERSHOOTS toward a
//  supernormal version of it.
//
//  Human attractiveness ratings for the same 7-face continuum correlated with
//  chicken peck counts at r² = 0.98, implying that human "beauty" perception may
//  be a by-product of sex-discrimination circuitry rather than a special faculty.
//
//  OUR SIMULATION
//  ──────────────
//  face-api.js returns:
//    • gender           – 'male' | 'female'
//    • genderProbability – confidence for the predicted gender (0 → 1)
//
//  We first convert these to a continuous male(0) → female(1) axis:
//    mfPosition = gender === 'female' ? genderProbability : (1 − genderProbability)
//
//  We then measure "sex-typicality" as the distance from the androgynous
//  midpoint (0.5), normalised to [0, 1].
//
//  Finally we apply a peak-shift transfer function (power law) and map the
//  result to a 1–10 "peck score".

/**
 * Convert face-api.js gender output to a continuous male→female position.
 *
 * @param {string} gender           – 'male' | 'female'
 * @param {number} genderProbability – 0–1 confidence from face-api.js
 * @returns {number} mfPosition     – 0 (very male) … 1 (very female)
 */
function toMFPosition(gender, genderProbability) {
  // When gender === 'female' at 0.9 confidence → position 0.9 (strongly feminine)
  // When gender === 'male'   at 0.9 confidence → position 0.1 (strongly masculine)
  return gender === 'female' ? genderProbability : 1 - genderProbability;
}

/**
 * Core peak-shift transfer function.
 *
 * Maps sex-typicality (0 = androgynous, 1 = fully sex-typical) to a
 * normalised peck-response strength (0–1).
 *
 * WHY LOGIT, NOT A POWER LAW
 * ──────────────────────────
 * face-api.js's gender classifier is well-calibrated but its output
 * concentrates between 0.88 and 0.99 for most clearly-sexed faces.
 * A concave power law (exponent < 1) maps that whole compressed range
 * to scores of 8–10, producing the "everything is 9+" problem.
 *
 * A logit transform uncompresses the probability scale by working in
 * log-odds space, where equal probability ratios produce equal score
 * intervals.  Concretely:
 *
 *   genderProb  typicality   score (LOGIT_SCALE = 4.6)
 *   ─────────── ──────────   ───────────────────────────
 *   0.50         0.00         1.0  (androgynous)
 *   0.70         0.40         2.7
 *   0.80         0.60         3.7
 *   0.85         0.70         4.4
 *   0.90         0.80         5.3  ← typical selfie
 *   0.95         0.90         6.9
 *   0.97         0.94         7.6
 *   0.99         0.98         9.3  ← genuinely supernormal
 *
 * TUNING
 * ──────
 * Lower LOGIT_SCALE  → scores spread lower, harder to hit 9+.
 * Higher LOGIT_SCALE → scores compressed upward (approaches old behaviour).
 * Recommended range: 3.5 (harsh) … 5.5 (lenient).
 *
 * @param {number} typicality – sex-typicality, 0–1
 * @returns {number} peakResponse – peck-response strength, 0–1
 */
function peakShiftTransfer(typicality) {
  // LOGIT_SCALE: the logit value that maps to a response of 1.0 (score 10).
  // logit(0.99) ≈ 4.60, so setting this to 4.6 means only a face with
  // genderProbability ≥ 0.99 scores 10.  Decrease to make top scores easier.
  const LOGIT_SCALE = 4.6; // ← tune here

  // Re-express typicality as an approximate genderProbability [0.5, 1.0)
  const EPS  = 0.001; // prevent log(0)
  const prob = 0.5 + 0.5 * Math.min(1 - EPS, typicality);

  // logit(p) = ln(p / (1-p))  maps [0.5, 1) → [0, +∞)
  const logit = Math.log(prob / (1 - prob));

  return Math.min(1, Math.max(0, logit / LOGIT_SCALE));
}

/**
 * Compute the full peck score for a detected face.
 *
 * @param {string} gender           – 'male' | 'female' from face-api.js
 * @param {number} genderProbability – 0–1 from face-api.js
 * @returns {{
 *   score: number,         // 1.0–10.0, one decimal place
 *   chartPosition: number, // continuous 1–7 position on the 7-face continuum
 *   mfPosition: number,    // 0–1 male→female axis value
 *   typicality: number,    // 0–1 distance from androgynous center
 *   peakResponse: number,  // 0–1 peak-shift response strength
 *   label: string,         // human-readable score label
 *   description: string,   // explanatory sentence
 * }}
 */
function computePeckScore(gender, genderProbability) {

  // 1. Place on continuous male(0)→female(1) axis
  const mfPosition = toMFPosition(gender, genderProbability);

  // 2. Sex-typicality = distance from the androgynous midpoint (0.5), normalised to 0–1
  //    0 = perfectly androgynous (chicken's trained discrimination gives no signal)
  //    1 = fully sex-typical / supernormal stimulus
  const deviation   = Math.abs(mfPosition - 0.5);
  const typicality  = deviation / 0.5; // normalise from [0, 0.5] → [0, 1]

  // 3. Apply the peak-shift transfer function
  const peakResponse = peakShiftTransfer(typicality);

  // 4. Map to 1–10 peck score (one decimal)
  const rawScore = 1 + 9 * peakResponse;
  const score    = Math.round(rawScore * 10) / 10;

  // 5. Map mfPosition to the 7-face chart axis (continuous 1–7)
  //    1 = very masculine  (mfPosition ≈ 0.0)
  //    4 = androgynous     (mfPosition ≈ 0.5)
  //    7 = very feminine   (mfPosition ≈ 1.0)
  const chartPosition = 1 + mfPosition * 6;

  // 6. Generate label and description
  const genderWord = gender === 'male' ? 'masculine' : 'feminine';
  const { label, description } = scoreText(score, typicality, genderWord);

  return {
    score:         Math.max(1, Math.min(10, score)),
    chartPosition,
    mfPosition,
    typicality,
    peakResponse,
    label,
    description,
  };
}

/**
 * Generate a score label and explanatory description.
 * Thresholds are calibrated to the logit-based score distribution.
 *
 * With LOGIT_SCALE = 4.6, approximate score ranges:
 *   score < 3   → genderProb < 0.75  (androgynous)
 *   score 3–5   → genderProb 0.75–0.88  (moderately sex-typical)
 *   score 5–7.5 → genderProb 0.88–0.96  (clearly sex-typical / most real faces)
 *   score > 7.5 → genderProb > 0.96  (supernormal stimulus)
 */
function scoreText(score, typicality, genderWord) {
  if (score < 3) {
    return {
      label: 'Androgynous centre',
      description:
        'This face sits near the androgynous midpoint of the sex continuum. ' +
        "The chicken's discrimination training produces a weak generalisation " +
        'signal here — low peck rate. In receiver-bias terms: ambiguous stimulus, ' +
        'no strong response.',
    };
  }
  if (score < 5) {
    return {
      label: 'Mild sex typicality',
      description:
        `Mildly ${genderWord}. The chicken generalises from its training and ` +
        'produces a below-average peck response. The face is directionally ' +
        'sex-typical but sits closer to the androgynous centre than the ' +
        'trained stimulus.',
    };
  }
  if (score < 7.5) {
    return {
      label: 'Clearly sex-typical',
      description:
        `Clearly ${genderWord} — in the same range as the trained stimulus. ` +
        'The generalisation gradient predicts moderate-to-good peck responses here. ' +
        'This is where most real human faces land, which maps to the middle of ' +
        "Ghirlanda et al.'s 7-face continuum.",
    };
  }
  return {
    label: 'Supernormal stimulus',
    description:
      `Strongly ${genderWord} — supernormal stimulus territory. ` +
      'Peak shift predicts high peck rates: the face pushes sex-typical features ' +
      'past the trained stimulus, triggering the overshoot that Ghirlanda et al. ' +
      'identified as the mechanism behind human attractiveness ratings correlating ' +
      'with peck counts at r² = 0.98.',
  };
}

// ─── Generalisation Gradient Chart Data ──────────────────────────────────────
//
//  The paper used a 7-face continuum blended from very masculine (face 1) to
//  very feminine (face 7).  Chickens trained female→reward showed a roughly
//  monotonic increasing peck gradient from face 1 to 7, with peak shift pushing
//  the maximum response to face 7 (the supernormal feminine face).
//
//  We extend this symmetrically: both poles are supernormal stimuli relative to
//  the trained average stimuli, producing the U-shaped curve below.
//
//  These values are *illustrative* — they match the qualitative shape of
//  Ghirlanda's Figure 2 while generalising symmetrically.

const GRADIENT_LABELS = [
  'Very\nMasculine',
  'Masculine',
  'Slightly\nMasc.',
  'Androgynous',
  'Slightly\nFem.',
  'Feminine',
  'Very\nFeminine',
];

// Relative peck frequency (%) for each of the 7 positions
// U-shaped: high at extremes (supernormal), low at androgynous centre
const GRADIENT_DATA = [80, 60, 38, 14, 38, 60, 82];

// Colours for the 7 bars; highlighted bar is set in updateChart()
const BAR_COLOR_NORMAL    = 'rgba(232, 115, 26, 0.55)';
const BAR_COLOR_HIGHLIGHT = 'rgba(217, 79, 43, 0.95)';

// ─── Chart Rendering ─────────────────────────────────────────────────────────

let gradientChart = null;

function initChart() {
  const ctx = document.getElementById('gradientChart').getContext('2d');

  gradientChart = new Chart(ctx, {
    data: {
      labels: GRADIENT_LABELS,
      datasets: [
        {
          // Bars: simulated peck frequency per face position
          type: 'bar',
          label: 'Predicted peck frequency (%)',
          data: GRADIENT_DATA,
          backgroundColor: new Array(7).fill(BAR_COLOR_NORMAL),
          borderColor:     new Array(7).fill('rgba(232, 115, 26, 0.8)'),
          borderWidth: 1.5,
          borderRadius: 4,
          order: 2,
        },
        {
          // Smooth line overlay showing the theoretical peak-shift curve
          type: 'line',
          label: 'Peak-shift curve (theory)',
          data: GRADIENT_DATA,
          borderColor: 'rgba(245, 200, 66, 0.7)',
          borderWidth: 2.5,
          pointRadius: 0,
          tension: 0.45,
          fill: false,
          order: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 800, easing: 'easeOutQuart' },
      plugins: {
        legend: {
          labels: {
            font: { size: 11 },
            color: '#5A3820',
          },
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.parsed.y}% relative peck frequency`,
          },
        },
      },
      scales: {
        x: {
          ticks: {
            font: { size: 10 },
            color: '#5A3820',
            // Render multi-line labels
            callback(val) { return this.getLabelForValue(val).split('\n'); },
          },
          grid: { display: false },
        },
        y: {
          title: {
            display: true,
            text: 'Relative peck frequency (%)',
            font: { size: 11 },
            color: '#5A3820',
          },
          min: 0,
          max: 100,
          ticks: { font: { size: 10 }, color: '#888' },
          grid: { color: 'rgba(0,0,0,0.05)' },
        },
      },
    },
  });
}

/**
 * Highlight the bar closest to the uploaded face's chart position.
 * @param {number} chartPosition – continuous 1–7 value
 */
function updateChart(chartPosition) {
  if (!gradientChart) return;

  // Convert continuous 1–7 to 0-based index, clamped
  const idx = Math.max(0, Math.min(6, Math.round(chartPosition) - 1));

  const bgColors = GRADIENT_DATA.map((_, i) =>
    i === idx ? BAR_COLOR_HIGHLIGHT : BAR_COLOR_NORMAL,
  );
  const bdColors = GRADIENT_DATA.map((_, i) =>
    i === idx ? 'rgba(217, 79, 43, 1)' : 'rgba(232, 115, 26, 0.8)',
  );

  gradientChart.data.datasets[0].backgroundColor = bgColors;
  gradientChart.data.datasets[0].borderColor      = bdColors;
  gradientChart.update();
}

// ─── Face Detection ──────────────────────────────────────────────────────────

/**
 * Load the three face-api.js model networks we need.
 * Progress is reported via a callback so the UI can show a progress bar.
 *
 * Networks:
 *   tinyFaceDetector  – lightweight SSD face locator
 *   faceLandmark68TinyNet – 68-point landmark predictor (tiny version)
 *   ageGenderNet      – age + gender classification head
 *
 * @param {(fraction: number) => void} onProgress
 */
async function loadModels(onProgress) {
  const nets = [
    { net: faceapi.nets.tinyFaceDetector,    label: 'face detector'  },
    { net: faceapi.nets.faceLandmark68TinyNet, label: 'landmarks'    },
    { net: faceapi.nets.ageGenderNet,          label: 'age/gender'   },
  ];

  for (let i = 0; i < nets.length; i++) {
    onProgress(i / nets.length);
    await nets[i].net.loadFromUri(MODEL_URL);
    onProgress((i + 1) / nets.length);
  }
}

/**
 * Run face detection + landmark + age/gender inference on an HTMLImageElement
 * or HTMLCanvasElement.
 *
 * Returns null if no face is found.
 *
 * @param {HTMLImageElement|HTMLCanvasElement} input
 * @returns {Promise<faceapi.WithAge<faceapi.WithGender<faceapi.WithFaceLandmarks<faceapi.WithFaceDetection<{}>>>> | null>}
 */
async function detectFace(input) {
  return faceapi
    .detectSingleFace(input, DETECTOR_OPTIONS)
    .withFaceLandmarks(true)  // true = use tiny 68-point model
    .withAgeAndGender();
}

/**
 * Draw the detected face (with landmarks) onto a canvas element, scaled to fit.
 *
 * @param {HTMLImageElement|HTMLCanvasElement} sourceImage
 * @param {HTMLCanvasElement} targetCanvas
 * @param {object} detection – face-api.js detection result
 */
function drawFaceOnCanvas(sourceImage, targetCanvas, detection) {
  const MAX_DIM = 340;
  const src = { w: sourceImage.naturalWidth || sourceImage.width,
                h: sourceImage.naturalHeight || sourceImage.height };

  // Scale so the longest side = MAX_DIM
  const scale  = Math.min(MAX_DIM / src.w, MAX_DIM / src.h, 1);
  const width  = Math.round(src.w * scale);
  const height = Math.round(src.h * scale);

  targetCanvas.width  = width;
  targetCanvas.height = height;

  const ctx = targetCanvas.getContext('2d');
  ctx.drawImage(sourceImage, 0, 0, width, height);

  // Resize detections to match the scaled canvas
  const resized = faceapi.resizeResults(detection, { width, height });

  // Draw bounding box (chicken-themed colour)
  const box = resized.detection.box;
  ctx.strokeStyle = '#D94F2B';
  ctx.lineWidth   = 2.5;
  ctx.strokeRect(box.x, box.y, box.width, box.height);

  // Draw 68-point landmarks — wrap in array; face-api.js draw helpers
  // accept either a single WithFaceLandmarks result or an array of them,
  // but wrapping avoids an internal type-check edge case in v0.22.x.
  faceapi.draw.drawFaceLandmarks(targetCanvas, [resized]);
}

// ─── UI helpers ──────────────────────────────────────────────────────────────

/** Show one section, hide all others listed. */
function showOnly(visibleId, ...hideIds) {
  hideIds.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = 'none';
  });
  const el = document.getElementById(visibleId);
  if (el) el.style.display = '';
}

/** Animate the peck score onto the score card. */
function renderScore(result) {
  const { score, label, description } = result;

  // Score number
  document.getElementById('scoreNumber').textContent = score.toFixed(1);

  // Score bar (0–100 % width)
  const pct = ((score - 1) / 9) * 100;
  // Use setTimeout so the CSS transition fires after display:block
  setTimeout(() => {
    document.getElementById('scoreBar').style.width = pct + '%';
  }, 80);

  // Label and description
  document.getElementById('scoreTag').textContent         = label;
  document.getElementById('scoreDescription').textContent = description;

  // Chicken peck animation — speed tied to score
  const chicken = document.getElementById('chickenEmoji');
  chicken.classList.remove('peck-fast', 'peck-med', 'peck-slow', 'is-pecking');

  if (score >= 7.5) {
    chicken.style.setProperty('--peck-speed', '0.25s');
    chicken.classList.add('is-pecking');
    scheduleSparks(chicken, 8);
  } else if (score >= 4.5) {
    chicken.style.setProperty('--peck-speed', '0.55s');
    chicken.classList.add('is-pecking');
    scheduleSparks(chicken, 4);
  } else {
    chicken.style.setProperty('--peck-speed', '1.1s');
    chicken.classList.add('is-pecking');
    scheduleSparks(chicken, 1);
  }
}

/**
 * Emit flying spark/feather emojis around the chicken for visual flair.
 * @param {HTMLElement} chickenEl
 * @param {number} count – number of sparks to fire
 */
function scheduleSparks(chickenEl, count) {
  const stage  = document.getElementById('peckSparks');
  const sparks = ['🥚', '🪶', '⭐', '✨', '💫'];
  stage.innerHTML = '';

  for (let i = 0; i < count; i++) {
    setTimeout(() => {
      const span = document.createElement('span');
      span.className = 'peck-spark';
      span.textContent = sparks[Math.floor(Math.random() * sparks.length)];
      // Random direction offset for the CSS animation
      const angle = (Math.random() * 360) * (Math.PI / 180);
      const dist  = 40 + Math.random() * 40;
      span.style.setProperty('--dx', Math.cos(angle) * dist + 'px');
      span.style.setProperty('--dy', Math.sin(angle) * dist + 'px');
      span.style.left = (30 + Math.random() * 40) + '%';
      span.style.top  = (10 + Math.random() * 40) + '%';
      stage.appendChild(span);
      // Remove after animation finishes to avoid DOM bloat
      setTimeout(() => span.remove(), 650);
    }, i * 180);
  }
}

/** Write face metadata line under the face canvas. */
function renderFaceMeta(detection) {
  const age     = Math.round(detection.age);
  const gendCap = detection.gender.charAt(0).toUpperCase() + detection.gender.slice(1);
  const conf    = Math.round(detection.genderProbability * 100);
  document.getElementById('faceMeta').textContent =
    `Detected: ${gendCap} (${conf}% confidence) · Estimated age: ${age}`;
}

/** Show an error message in the error state box. */
function showError(msg) {
  document.getElementById('errorMessage').textContent = msg;
  showOnly('errorState', 'loadingState', 'uploadSection', 'analyzingState', 'resultsSection');
}

// ─── Webcam helpers ───────────────────────────────────────────────────────────

let webcamStream = null;

async function startWebcam() {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
    const video  = document.getElementById('webcamVideo');
    video.srcObject = webcamStream;
    showOnly('webcamArea', 'dropZone');
    document.getElementById('uploadSection').style.display = '';
  } catch (err) {
    showError('Webcam access denied or unavailable. Try uploading a photo instead.');
  }
}

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  const video = document.getElementById('webcamVideo');
  video.srcObject = null;
}

/**
 * Capture the current webcam frame into an HTMLCanvasElement.
 * @returns {HTMLCanvasElement}
 */
function captureFrame() {
  const video  = document.getElementById('webcamVideo');
  const canvas = document.getElementById('snapCanvas');
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  return canvas;
}

// ─── Main analysis pipeline ──────────────────────────────────────────────────

/**
 * Run the full analysis: detect face → compute score → render results.
 * @param {HTMLImageElement|HTMLCanvasElement} imageEl
 */
async function analyseImage(imageEl) {
  // Show analysing spinner
  showOnly('analyzingState', 'uploadSection', 'resultsSection', 'errorState');

  try {
    const detection = await detectFace(imageEl);

    if (!detection) {
      showError(
        'No face detected. Try a clearer, well-lit photo with the face \
front-on and unobstructed. Glasses, masks, or extreme angles can confuse the model.',
      );
      return;
    }

    // Compute peck score
    const result = computePeckScore(detection.gender, detection.genderProbability);

    // Draw face onto the face card canvas
    const faceCanvas = document.getElementById('faceCanvas');
    drawFaceOnCanvas(imageEl, faceCanvas, detection);

    // Render score card
    renderScore(result);
    renderFaceMeta(detection);

    // Update chart
    updateChart(result.chartPosition);

    // Show results
    showOnly('resultsSection', 'analyzingState', 'uploadSection', 'errorState');

  } catch (err) {
    console.error('Analysis error:', err);
    showError('Something went wrong during analysis. Check the console for details.');
  }
}

// ─── Entry point ─────────────────────────────────────────────────────────────

async function init() {
  // Show loading state while models download
  showOnly('loadingState', 'uploadSection', 'resultsSection', 'errorState', 'analyzingState');
  document.getElementById('loadingText').textContent = 'Downloading face-api.js models…';

  const progressBar = document.getElementById('progressBar');

  try {
    await loadModels(fraction => {
      progressBar.style.width = Math.round(fraction * 100) + '%';
      const labels = ['face detector', 'landmarks', 'age/gender'];
      const idx    = Math.min(Math.floor(fraction * 3), 2);
      document.getElementById('loadingText').textContent =
        `Loading ${labels[idx]} model… (${Math.round(fraction * 100)}%)`;
    });
  } catch (err) {
    console.error('Model loading failed:', err);
    showError(
      'Failed to download face-api.js models from the CDN. ' +
      'Check your internet connection, or see the README for local model setup.',
    );
    return;
  }

  // Models ready — show the upload section
  showOnly('uploadSection', 'loadingState', 'errorState');

  // Init the Chart.js gradient chart now (needs DOM to exist)
  initChart();

  // ── Event: file picker ─────────────────────────────────────────────────────
  const fileInput = document.getElementById('fileInput');
  fileInput.addEventListener('change', async () => {
    const file = fileInput.files[0];
    if (!file) return;
    fileInput.value = ''; // reset so the same file can be re-selected
    const img = await fileToImage(file);
    await analyseImage(img);
  });

  // ── Event: drag & drop ────────────────────────────────────────────────────
  const dropZone = document.getElementById('dropZone');

  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', async e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (!file || !file.type.startsWith('image/')) {
      showError('Please drop an image file (JPG, PNG, or WebP).');
      return;
    }
    const img = await fileToImage(file);
    await analyseImage(img);
  });

  // Clicking the drop zone also opens the file picker (but not when clicking buttons)
  dropZone.addEventListener('click', e => {
    // Only open file picker when clicking the zone itself, not child buttons/labels
    if (e.target === dropZone || e.target.classList.contains('drop-zone-inner') ||
        e.target.classList.contains('drop-icon') || e.target.classList.contains('drop-title') ||
        e.target.classList.contains('drop-or') || e.target.classList.contains('drop-hint')) {
      fileInput.click();
    }
  });

  // ── Event: webcam ──────────────────────────────────────────────────────────
  document.getElementById('webcamBtn').addEventListener('click', startWebcam);

  document.getElementById('captureBtn').addEventListener('click', async () => {
    const frame = captureFrame();
    stopWebcam();
    document.getElementById('webcamArea').style.display = 'none';
    document.getElementById('dropZone').style.display   = '';
    await analyseImage(frame);
  });

  document.getElementById('closeWebcamBtn').addEventListener('click', () => {
    stopWebcam();
    document.getElementById('webcamArea').style.display = 'none';
    document.getElementById('dropZone').style.display   = '';
  });

  // ── Event: try again ───────────────────────────────────────────────────────
  document.getElementById('tryAgainBtn').addEventListener('click', resetToUpload);

  // ── Event: retry after error ───────────────────────────────────────────────
  document.getElementById('retryBtn').addEventListener('click', resetToUpload);
}

function resetToUpload() {
  // Reset score bar immediately (before display change)
  document.getElementById('scoreBar').style.width = '0%';

  // Stop chicken animation
  const chicken = document.getElementById('chickenEmoji');
  chicken.classList.remove('is-pecking', 'peck-fast', 'peck-med', 'peck-slow');

  // Clear face canvas
  const fc  = document.getElementById('faceCanvas');
  const ctx = fc.getContext('2d');
  ctx.clearRect(0, 0, fc.width, fc.height);

  // Reset chart bar colours
  if (gradientChart) {
    gradientChart.data.datasets[0].backgroundColor = new Array(7).fill(BAR_COLOR_NORMAL);
    gradientChart.data.datasets[0].borderColor      = new Array(7).fill('rgba(232, 115, 26, 0.8)');
    gradientChart.update('none'); // no animation on reset
  }

  showOnly('uploadSection', 'resultsSection', 'errorState', 'analyzingState');
}

// ─── Utility: File → HTMLImageElement ────────────────────────────────────────

/**
 * Convert a File object to a fully-loaded HTMLImageElement.
 * The object URL is revoked once the image has loaded to free memory.
 *
 * @param {File} file
 * @returns {Promise<HTMLImageElement>}
 */
function fileToImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload  = () => { URL.revokeObjectURL(url); resolve(img); };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('Failed to load image')); };
    img.src = url;
  });
}

// ─── Boot ─────────────────────────────────────────────────────────────────────

init().catch(err => {
  console.error('Fatal init error:', err);
  document.getElementById('errorMessage').textContent =
    'Unexpected initialisation error. Check the browser console.';
  showOnly('errorState', 'loadingState');
});
