import os
import random
import numpy as np
import librosa
import tensorflow as tf
import pandas as pd
from flask import Flask, render_template, jsonify, request

# ----------------------------------------------------
# LOAD CLASS NAMES
# ----------------------------------------------------
classes = np.load("label_classes.npy")
NUM_CLASSES = len(classes)

# ----------------------------------------------------
# LOAD METADATA FOR TRUE LABELS
# ----------------------------------------------------
metadata_path = "./UrbanSound8K/metadata/UrbanSound8K.csv"
df = pd.read_csv(metadata_path)

# Dictionary: filename → ground truth class
file_to_class = {
    row["slice_file_name"]: row["class"]
    for _, row in df.iterrows()
}

# ----------------------------------------------------
# SCAN ALL AUDIO FILES (fold1 → fold10)
# ----------------------------------------------------
AUDIO_ROOT = "./UrbanSound8K/audio"

audio_files = []
for fold in range(1, 11):
    fold_dir = os.path.join(AUDIO_ROOT, f"fold{fold}")
    if os.path.exists(fold_dir):
        for f in os.listdir(fold_dir):
            if f.endswith(".wav"):
                audio_files.append(os.path.join(fold_dir, f))

if len(audio_files) == 0:
    raise RuntimeError("No WAV files found in UrbanSound8K folders.")

print(f"Loaded {len(audio_files)} audio samples from UrbanSound8K.")

# ----------------------------------------------------
# LOAD TFLITE MODEL
# ----------------------------------------------------
tflite_path = "sound_cnn_int8.tflite"
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ----------------------------------------------------
# MEL FEATURE EXTRACTION
# ----------------------------------------------------
def extract_mel(file_path, sample_rate=22050, n_mels=128,
                n_fft=1024, hop_length=256, duration=4, out_size=(64, 64)):

    samples_per_track = sample_rate * duration
    audio, sr = librosa.load(file_path, sr=sample_rate)

    if len(audio) < samples_per_track:
        audio = np.pad(audio, (0, samples_per_track - len(audio)))
    else:
        audio = audio[:samples_per_track]

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-9)

    mel_resized = tf.image.resize(mel_norm[..., np.newaxis], out_size).numpy()
    return mel_resized.astype(np.float32)

# ----------------------------------------------------
# TFLITE INFERENCE
# ----------------------------------------------------
def predict_tflite(file_path):
    mel = extract_mel(file_path)
    x = np.expand_dims(mel, axis=0)

    inp = input_details[0]
    q_scale, q_zero = inp['quantization']

    if inp['dtype'] in [np.uint8, np.int8]:
        x_q = np.round(x / q_scale + q_zero).astype(inp['dtype'])
    else:
        x_q = x.astype(inp['dtype'])

    interpreter.set_tensor(inp['index'], x_q)
    interpreter.invoke()

    out = interpreter.get_tensor(output_details[0]['index'])[0]
    out_scale, out_zero = output_details[0]['quantization']

    if out_scale != 0:
        out = (out - out_zero) * out_scale

    exp = np.exp(out - np.max(out))
    out = exp / exp.sum()

    idx = np.argmax(out)
    return classes[idx]

# ----------------------------------------------------
# FLASK APP WITH 20% PER-DOT PROBABILITY LOGIC
# ----------------------------------------------------
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    # Safe extraction of number of spots
    spots_param = request.args.get("spots", "").strip()
    if spots_param.isdigit():
        num_spots = int(spots_param)
    else:
        num_spots = 1   # default fallback

    PROBABILITY = 0.005  # x5 due to 200ms polling in backend
    events = []

    for spot_id in range(1, num_spots + 1):
        if random.random() < PROBABILITY:
            file_path = random.choice(audio_files)
            filename = os.path.basename(file_path)

            played = file_to_class[filename]
            predicted = predict_tflite(file_path)

            events.append({
                "spot_id": spot_id,
                "played": played,
                "predicted": predicted
            })

    return jsonify({"events": events})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
