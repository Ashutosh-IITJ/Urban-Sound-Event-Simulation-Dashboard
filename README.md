# Urban Sound Event Simulation Dashboard

A Flask-based real-time dashboard that simulates multi-spot urban sound events and runs sound-class prediction using a TensorFlow Lite model.

## Author

**Ashutosh Kumar Shukla**

## What This Project Does

- Serves a live web dashboard with real-time spot visualization on a canvas.
- Shows an event log table with played vs predicted class labels.
- Tracks running prediction accuracy.
- Uses UrbanSound8K audio clips as simulated events.
- Extracts Mel spectrogram features from random clips.
- Runs inference with `sound_cnn_int8.tflite`.

## Tech Stack

- Python
- Flask
- TensorFlow / TFLite
- Librosa
- NumPy / Pandas
- Tailwind CSS (CDN)

## Project Structure

```text
.
├── app.py
├── templates/
│   └── index.html
├── sound_cnn_int8.tflite
├── sound_cnn.h5
├── label_classes.npy
├── classes.txt
├── project.ipynb
└── UrbanSound8K/          # local dataset folder (ignored in git)
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure the following files/folders exist locally:

- `sound_cnn_int8.tflite`
- `label_classes.npy`
- `UrbanSound8K/metadata/UrbanSound8K.csv`
- `UrbanSound8K/audio/fold1 ... fold10`

## Run

```bash
python3 app.py
```

Then open: `http://127.0.0.1:5000`

## Notes for GitHub Upload

- This repo is prepared to avoid GitHub size limit issues.
- Large local artifacts and datasets are ignored via `.gitignore`.
- Ignored path: `UrbanSound8K/` (~6.7GB)
- Ignored file: `Xmel.npy` (~137MB, exceeds GitHub 100MB/file limit)
- Ignored file: `y.npy` (local training artifact)

If someone clones this repo, they must download UrbanSound8K separately and place it in `UrbanSound8K/`.

## API Endpoint

- `GET /api/status?spots=<N>`
- Returns simulated events with keys `spot_id`, `played`, and `predicted`.

## Optional: Initialize and Push to a New Repo

```bash
git init
git add .
git commit -m "Initial commit: Urban sound simulation dashboard"
git branch -M main
git remote add origin <your-new-repo-url>
git push -u origin main
```
