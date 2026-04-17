import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import io
import soundfile as sf
from torchaudio import transforms


# Model
class CheckAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x

#Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# LOAD MODEL
model = CheckAudio().to(device)
model.load_state_dict(torch.load("model_dataset.pth", map_location=device))
model.eval()


# LABELS
classes = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised",
    8: "unknown",
    9: "unknown"
}

# AUDIO SETTINGS
transform = transforms.MelSpectrogram(sample_rate=48000, n_mels=32)
max_len = 1200


def check_dataset(waveform, sr):
    if sr != 48000:
        resample = transforms.Resample(orig_freq=sr, new_freq=48000)
        waveform = resample(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))

    return spec


# STREAMLIT UI
st.title("🎧 Audio Emotion")

audio_file = st.file_uploader("WAV file", type=["wav"])

if audio_file:
    st.audio(audio_file)

if st.button("Predict"):
    if audio_file is None:
        st.warning("Upload audio first!")
    else:
        try:
            data = audio_file.read()
            wf, sr = sf.read(io.BytesIO(data), dtype="float32")

            wf = torch.tensor(wf)

            if wf.dim() == 1:
                wf = wf.unsqueeze(0)

            spec = check_dataset(wf, sr).unsqueeze(0).to(device)

            with torch.no_grad():
                y_pred = model(spec)
                pred = torch.argmax(y_pred, dim=1).item()

            label = classes.get(pred, "unknown")

            st.success(f"Prediction: {label}")

        except Exception as e:
            st.error(f"Error: {e}")