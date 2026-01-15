from faster_whisper import WhisperModel
import os

AUDIO_PATH = "audio/sample_call.wav"
OUTPUT_PATH = "transcripts/sample_call.txt"

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

segments, info = model.transcribe(AUDIO_PATH)

os.makedirs("transcripts", exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for segment in segments:
        f.write(segment.text + "\n")

print("Transcription saved:", OUTPUT_PATH)
