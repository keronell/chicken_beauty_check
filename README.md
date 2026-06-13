# 🐔 Chicken Beauty Judge

A scientifically honest, playful recreation of:

> **Ghirlanda, S., Jansson, L., & Enquist, M. (2002).**  
> "Chickens prefer beautiful humans."  
> *Proceedings of the Royal Society B: Biological Sciences, 269*(1501), 1727–1730.  
> [doi:10.1098/rspb.2002.2111](https://doi.org/10.1098/rspb.2002.2111)  
> 🏆 Ig Nobel Prize in Biology, 2003

---

## What this is (and is not)

This app is **not** a beauty detector. It is a science toy that simulates one
specific finding: the **peak-shift** mechanism described in the 2002 study.

### The actual study

White Leghorn chickens were trained to discriminate an average male human face
from an average female human face. They were then shown a 7-face continuum
blended from very masculine (face 1) to very feminine (face 7).

The chickens pecked **most** at face 7 — the most exaggerated feminine face,
which was *more* feminine than any face they had ever been trained on. This is
classic **peak shift** (also called the "behavioural peak shift" effect, first
described by Hanson, 1959, in pigeons): after discrimination training, organisms
generalise *past* the rewarded stimulus toward an exaggerated version of it.

Human raters of attractiveness on the same face set correlated with the
chickens' peck counts at **r² = 0.98**. The authors concluded that human
"beauty" perception may be a by-product of general sex-discrimination circuitry,
not a specialised aesthetic faculty.

### What the "peck score" actually measures

The score is a proxy for **sex-typicality / supernormal stimulus strength**, not
attractiveness:

1. **face-api.js** detects the face and returns a gender probability
   (0 = male, 1 = female).
2. That probability is converted to a continuous **male ↔ female axis position**.
3. The **distance from the androgynous midpoint** (sex-typicality) is computed.
4. A **peak-shift transfer function** (power law, exponent = 0.65) maps
   sex-typicality to a peck-response strength.
5. The result is mapped to a **1–10 peck score**.

The score is **symmetric**: very masculine faces and very feminine faces both
score high (both are supernormal stimuli for their respective training
directions). An androgynous face scores lowest.

### Why the number is a joke

- The gender model in face-api.js carries demographic biases: it performs worse
  on faces of colour, older faces, non-binary-presenting faces, and faces with
  heavy makeup or accessories.
- The real chickens were trained on *specific* average-face composites; we are
  approximating with a general-purpose gender classifier.
- The 2002 study used 30 chickens and 7 face images. Statistical power was
  limited.

The Ig Nobel Committee agreed. That is why they gave it a prize.

---

## Running locally

No build step required. Open `index.html` directly in any modern browser:

```bash
# Option A: just open the file
open index.html          # macOS
xdg-open index.html      # Linux
start index.html         # Windows

# Option B: serve from localhost (avoids any file:// quirks)
python3 -m http.server 8080
# then visit http://localhost:8080
```

On first load the app downloads ~8 MB of face-api.js model weights from
[jsDelivr](https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@0.22.2/weights/).
After that initial download the models are typically cached by the browser.

### Offline / local model setup (optional)

If you want to run fully offline, download the model weights from the
[face-api.js weights folder](https://github.com/justadudewhohacks/face-api.js/tree/0.22.2/weights)
and place them in a `weights/` subdirectory next to `index.html`. Then change
the constant at the top of `app.js`:

```js
const MODEL_URL = './weights';
```

You need these weight files:
- `tiny_face_detector_model-*`
- `face_landmark_68_tiny_model-*`
- `age_gender_model-*`

---

## Tuning the peak-shift function

The core scoring lives in `app.js` → `peakShiftTransfer()`. One constant
controls score spread:

```js
const LOGIT_SCALE = 4.6; // ← tune here
```

The function uses a **logit transform** rather than a simple power law. Because
face-api.js concentrates most gender-probability outputs between 0.88 and 0.99,
a concave power law maps nearly everything to 9–10. The logit transform works in
log-odds space, spreading those clustered values across the full 1–10 range.

| `LOGIT_SCALE` | Effect |
|---------------|--------|
| `3.0` | Harsh — only genderProb ≥ 0.95 scores above 7. Most faces score 3–6. |
| `4.6` (default) | Balanced — typical selfie (~0.90 prob) → ~5.3. Supernormal (0.99) → 9.3. |
| `6.0` | Lenient — scores cluster higher; 0.90 prob → ~6.5. |

You can also edit `GRADIENT_DATA` in `app.js` to change the shape of the
7-bar generalisation gradient chart.

---

## Tech stack

| Concern | Library |
|---------|---------|
| Face detection, landmarks | [face-api.js 0.22.2](https://github.com/justadudewhohacks/face-api.js) (TensorFlow.js backend) |
| Generalisation gradient chart | [Chart.js 4.4](https://www.chartjs.org/) |
| Styling | Plain CSS (no framework) |
| Backend | None — everything runs in the browser |

No image data ever leaves the user's device.

---

## Responsible use

- **Adults and consenting subjects only.** Do not use photos of minors or
  anyone who has not agreed to this use.
- This app is a science demonstration. The score is meaningless as a judgment
  of worth, attractiveness, or any other human quality.
- The gender model carries demographic biases; do not treat its output as
  authoritative.

---

## Licence

MIT. Cite Ghirlanda et al. (2002) if you use the science.
