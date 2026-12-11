# ASL Translator

A browser-based prototype for recognizing **static ASL fingerspelled letters** using MediaPipe hand landmarks and a small NumPy neural network.

> This is an experimental learning project, not a complete ASL translator. It does not recognize movement-based signs, facial expressions, ASL grammar, or conversations. Do not rely on it for important communication.

## How it works

1. The browser asks for camera permission and uses MediaPipe Tasks Vision to find one hand.
2. The browser sends the 21 hand landmarks to the Flask API.
3. The API normalizes the landmarks and runs the exported neural-network weights.
4. The browser smooths predictions and requires a stable handshape before adding a letter.

The supported alphabet is **A–I, K–Y** (J and Z require movement and are not included).

## Important: train the model before deploying

The trained model file is **not included** in this repository. The API deliberately returns HTTP 503 when `api/model_weights.npz` is missing rather than pretending every hand is a valid letter.

From the repository root, use Python 3.10 or 3.11 in a virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -r local_train/requirements_local.txt
python local_train/train_and_export.py
```

Training downloads the configured dataset and MediaPipe hand-landmarker model. It can take a while and requires an internet connection. The script writes:

- `local_train/asl_static_letters_data.npz` — extracted training landmarks
- `local_train/asl_model.joblib` — local scikit-learn model
- `api/model_weights.npz` — portable NumPy weights used by the deployed API

You can also run the GitHub Actions workflow **Train ASL model** from the Actions tab (choose **Run workflow** on `main`). It downloads the dataset, trains the static-letter model, and commits `api/model_weights.npz` to `main`. That commit triggers the Vercel deployment.

Do **not** upload the raw dataset or the `.joblib` file to Vercel; the API only needs `api/model_weights.npz`.

## Run locally

After training:

```bash
python api/index.py
```

Open http://127.0.0.1:5000. Camera access is supported on localhost. The health endpoint is http://127.0.0.1:5000/api/health.

## Deploy on Vercel

1. Import this GitHub repository into Vercel.
2. Use the repository root as the project root.
3. Keep the included `vercel.json`; it routes API requests to `api/index.py`.
4. Make sure `api/model_weights.npz` is committed before expecting predictions to work.
5. Deploy. Vercel will redeploy automatically when commits are pushed to the connected branch.

The web app uses MediaPipe Tasks Vision from jsDelivr and its hand-landmarker model from Google Cloud Storage, so the browser needs internet access. Camera permission requires HTTPS (Vercel provides this) or localhost.

## API

- `GET /api/health` — reports whether the trained model loaded.
- `POST /api/predict` — accepts JSON with `pts` (21 × 3), `w`, and `h`; returns class probabilities.
- `POST /api/clean` — tidies a short transcript.

The prediction endpoint validates dimensions and finite values, and it does not return made-up predictions when the model is unavailable.

## Notes

- The model is trained on a particular dataset and camera conditions can affect recognition quality.
- Keep your hand fully in frame, use even lighting, and present one letter at a time.
- A confidence score is not a guarantee that a prediction is correct.
