# AI-powered-audiobook-tool-MSR-team-
!pip install -q transformers accelerate sentencepiece torch gradio edge-tt
import gradio as gr
import asyncio, edge_tts, torch
from transformers import pipeline
pipe = pipeline(
    "text-generation",
    model="ibm-granite/granite-3.3-2b-instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
def rewrite_with_tone(text: str, tone: str) -> str:
    prompt = (
        f"Rewrite the following text in a {tone.lower()} tone while keeping meaning and clarity.\n\n"
        f"Original:\n{text}\n\nRewritten:"
    )
    response = pipe(prompt, max_new_tokens=300, do_sample=True, temperature=0.7)
    return response[0]["generated_text"].split("Rewritten:")[-1].strip()
VOICE_MAP = {
    "Female – Neutral": "en-US-AriaNeural",
    "Male – Neutral": "en-US-GuyNeural",
    "Female – Inspiring": "en-US-JennyNeural",
    "Male – Inspiring": "en-GB-RyanNeural",
    "Female – Suspenseful": "en-US-AmberNeural",
    "Male – Suspenseful": "en-US-ChristopherNeural",
}

async def tts_generate_async(text, voice):
    file_path = "echoverse_output.mp3"
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(file_path)
    return file_path

def generate_audio(text, tone, voice):
    if not text.strip():
        return "Please enter text.", "", None
    rewritten = rewrite_with_tone(text, tone)
    voice_id = VOICE_MAP.get(voice, "en-US-AriaNeural")
    audio_path = asyncio.run(tts_generate_async(rewritten, voice_id))
    return text, rewritten, audio_path

with gr.Blocks() as demo:
    gr.Markdown("## 🎧 EchoVerse – AI-Powered Audiobook Creator\nTransform text into expressive, downloadable narrations using IBM Granite + Microsoft Neural Voices.")

    with gr.Row():
        inp = gr.Textbox(label="Enter text or paragraph", lines=10, placeholder="Paste your story, article, or notes here...")
    with gr.Row():
        tone = gr.Radio(["Neutral", "Inspiring", "Suspenseful"], value="Neutral", label="Select Tone 🎭")
        voice = gr.Dropdown(list(VOICE_MAP.keys()), value="Female – Neutral", label="Select Voice 🎙️")

    btn = gr.Button("Generate Audiobook")
    with gr.Row():
        orig = gr.Textbox(label="Original Text", lines=6)
        rew = gr.Textbox(label="Tone-Adapted Text (Granite Output)", lines=6)
    audio_out = gr.Audio(label="🎵 Generated Audio", type="filepath")

    btn.click(fn=generate_audio, inputs=[inp, tone, voice], outputs=[orig, rew, audio_out])

demo.launch(share=True, debug=True)
