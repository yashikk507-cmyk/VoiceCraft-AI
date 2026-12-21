
import torch
import torchaudio
from pathlib import Path
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# Always use the terminal's current project folder
BASE_DIR = Path.cwd()

REFERENCE = BASE_DIR / "elevenlabs_reference.wav"
OUTPUT_DIR = BASE_DIR / "Generated_Audio"
OUTPUT_DIR.mkdir(exist_ok=True)

print("\nVOICECRAFT AI")
print("Project folder:", BASE_DIR)
print("Reference file:", REFERENCE)

if not REFERENCE.is_file():
    raise FileNotFoundError(f"Reference not found: {REFERENCE}")

# Load and prepare reference audio
audio, sr = torchaudio.load(str(REFERENCE))

if audio.shape[0] > 1:
    audio = audio.mean(dim=0, keepdim=True)

if sr != 24000:
    audio = torchaudio.functional.resample(audio, sr, 24000)

audio = audio[:, :24000 * 10]

CLEAN_REFERENCE = BASE_DIR / "voice_reference_10s.wav"
torchaudio.save(str(CLEAN_REFERENCE), audio, 24000)

print("Reference audio prepared successfully.")

# Load existing model on CPU
print("\nLoading Chatterbox...")
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
print("Model loaded!")

def generate(language):
    text = input("\nEnter your text: ").strip()

    if not text:
        print("Please enter text.")
        return

    print("\nGenerating with reference voice...")

    try:
        wav = model.generate(
            text=text,
            language_id=language,
            audio_prompt_path=str(CLEAN_REFERENCE),
            exaggeration=0.65,
            cfg_weight=0.35,
            temperature=0.65,
            repetition_penalty=1.2,
            min_p=0.05,
            top_p=0.95
        )

        wav = wav.detach().cpu()

        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        name = "Hindi" if language == "hi" else "English"
        output = OUTPUT_DIR / f"VoiceCraft_{name}.wav"

        torchaudio.save(str(output), wav, model.sr)

        print("\nAudio generated successfully!")
        print("Saved at:", output)

    except Exception as e:
        print("\nGeneration failed:", type(e).__name__, str(e))


while True:
    print("\n1. Generate Hindi")
    print("2. Generate English")
    print("3. Exit")

    choice = input("\nChoose: ").strip()

    if choice == "1":
        generate("hi")
    elif choice == "2":
        generate("en")
    elif choice == "3":
        break
    else:
        print("Invalid choice.")
