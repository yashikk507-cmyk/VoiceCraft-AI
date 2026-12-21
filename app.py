import os
import inspect
import uuid
import re
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL = None
MODEL_DEVICE = None

LANGUAGES = {
    "Hindi": "hi",
    "English": "en",
}

def choose_device(mode):
    if mode == "CPU only":
        return "cpu"
    if mode == "GPU only":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not detected. Install a CUDA-enabled PyTorch build or select CPU.")
        return "cuda"
    # Automatic: avoid a 4 GB VRAM card because the model plus audio decoder
    # and Windows display usage can exceed available VRAM.
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            if free_bytes >= 5 * 1024**3:
                return "cuda"
        except Exception:
            pass
    return "cpu"

def load_model(device_mode):
    global MODEL, MODEL_DEVICE
    requested_device = choose_device(device_mode)
    if MODEL is not None and MODEL_DEVICE == requested_device:
        return MODEL, MODEL_DEVICE

    MODEL = None
    MODEL_DEVICE = None
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    print(f"Loading Chatterbox Multilingual V3 on {requested_device}...")
    MODEL = ChatterboxMultilingualTTS.from_pretrained(device=requested_device)
    MODEL_DEVICE = requested_device
    return MODEL, MODEL_DEVICE

def generate(text, language, reference_audio, device_mode, expressiveness):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please enter some text first.")
    if len(text) > 6000:
        raise gr.Error("For the first version, keep each generation under 6,000 characters.")

    if reference_audio:
        if not os.path.isfile(reference_audio):
            raise gr.Error("The uploaded reference audio could not be found.")
        # A clean 5–15 second clip, one speaker, no music/noise, works best.
    model, device = load_model(device_mode)
    lang_id = LANGUAGES[language]

    # Emotion tags: [grave] [whispering] [angry] [emotional] [excited] [calm]
    EMOTIONS = {"calm":0.45,"grave":0.55,"whispering":0.35,"emotional":0.65,
                "sad":0.5,"excited":0.8,"angry":0.95,"powerful":0.85,"happy":0.7}
    if reference_audio:
        model.prepare_conditionals(reference_audio, exaggeration=float(expressiveness))
    pieces = []
    parts = re.split(r"\[(\w+)\]", text)
    emotion = float(expressiveness)
    for i, part in enumerate(parts):
        if i % 2 == 1:
            emotion = EMOTIONS.get(part.lower(), float(expressiveness)); continue
        for chunk in [c.strip() for c in re.split(r"(?<=[।.!?])\s+", part.strip()) if c.strip()]:
            wav = model.generate(chunk, language_id=lang_id,
                                 exaggeration=emotion, cfg_weight=0.35,
                                 temperature=0.65, repetition_penalty=1.2,
                                 min_p=0.05, top_p=0.95)
            pieces.append(wav.detach().float().cpu())
            pause = 0.45 if chunk.endswith("...") else 0.30
            pieces.append(torch.zeros(1, int(model.sr * pause)))
    audio = torch.cat(pieces, dim=1)

    if isinstance(audio, torch.Tensor):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio).squeeze()
    if audio.ndim != 1:
        audio = audio.reshape(-1)

    sample_rate = int(getattr(model, "sr", 24000))
    output_path = OUTPUT_DIR / f"voicecraft_{uuid.uuid4().hex[:10]}.wav"
    sf.write(str(output_path), audio, sample_rate)
    return str(output_path), f"Generated on **{device.upper()}** · {sample_rate} Hz · WAV"

with gr.Blocks(title="VoiceCraft AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ VoiceCraft AI
        **Private, local text-to-speech and consent-based voice cloning**

        Enter text, select Hindi or English, and optionally upload a voice sample.
        First launch downloads the model; later generations run locally.
        """
    )
    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="Text to speak",
                placeholder="यहाँ अपना टेक्स्ट लिखें… / Type your text here…",
                lines=7,
                max_lines=12
            )
            language = gr.Radio(
                choices=["Hindi", "English"],
                value="Hindi",
                label="Language"
            )
            reference = gr.Audio(
                label="Optional voice sample for cloning (WAV/MP3)",
                type="filepath",
                sources=["upload"]
            )
            gr.Markdown(
                "Use only your own voice or a voice you have explicit permission to clone. "
                "A clean 5–15 second sample with one speaker is recommended."
            )
        with gr.Column(scale=2):
            device = gr.Dropdown(
                choices=["Automatic (recommended)", "CPU only", "GPU only"],
                value="Automatic (recommended)",
                label="Hardware"
            )
            expressiveness = gr.Slider(
                minimum=0.25, maximum=1.0, value=0.55, step=0.05,
                label="Expressiveness (if supported by this model build)"
            )
            generate_btn = gr.Button("Generate speech", variant="primary")
            audio_output = gr.Audio(label="Generated voice", type="filepath")
            status = gr.Markdown()

    generate_btn.click(
        fn=generate,
        inputs=[text_input, language, reference, device, expressiveness],
        outputs=[audio_output, status]
    )

    gr.Markdown(
        """
        ---
        **Notes:** This is a local AI tool, not an ElevenLabs clone. Quality and cloning similarity
        depend on the model, language, and reference recording. This model includes an
        imperceptible audio watermark. Do not use generated voices to impersonate people,
        deceive listeners, or create fraudulent content.
        """
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
