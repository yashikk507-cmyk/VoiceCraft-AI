# VoiceCraft AI

Free, fully local Hindi + English text-to-speech with expressive emotion tags and voice cloning, built on Chatterbox Multilingual TTS. Runs on CPU, no API key, no credits.

## Features

- Hindi and English narration from text
- Emotion tags in the script: `[grave]`, `[whispering]`, `[angry]`, `[emotional]`, `[excited]`, `[calm]`, `[sad]`, `[happy]`, `[powerful]`
- Voice cloning from a short clean reference recording
- Long scripts are split into sentences automatically, with natural pauses
- Gradio web UI, plus a terminal test script

## Demo

Listen to `samples/demo-hindi-expressive.wav` — Hindi narration generated locally on CPU.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps "https://github.com/resemble-ai/chatterbox/archive/refs/heads/master.zip"
```

Download the Hindi model files into a `model/` folder next to `app.py`:

- Base files from `ResembleAI/chatterbox` (Hugging Face)
- `t3_hi.safetensors` from `ResembleAI/Chatterbox-Multilingual-hi`

## Run

```bash
python app.py
```

Open http://127.0.0.1:7860, paste a script with emotion tags, upload a clean reference voice, keep hardware on **CPU only**, and generate.

Example script:

```
[grave] शादी से ठीक एक दिन पहले, एक दुल्हन ने चिट्ठी लिखी।
[whispering] और वो चिट्ठी, दूल्हे के लिए नहीं थी।
[excited] कृष्ण आ चुके हैं!
```

## Notes

- CPU generation is slower than cloud TTS, but it is free and unlimited.
- A clean, continuous reference recording (no long silences) gives the best clone.
- Avoid `...` in scripts; use commas and full stops for pauses.

## Built by

Yashik Dhiman
