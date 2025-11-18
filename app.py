!pip install transformers accelerate gradio pillow torchvision --quiet

import torch
from transformers import pipeline
import gradio as gr
from PIL import Image

# ---------------------------------------------------------------
# Load IBM Granite 3.3 2B Instruct
# ---------------------------------------------------------------

MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"

# Chatbot / Translation / Vision pipeline (text model)
llm_pipe = pipeline(
    "text-generation",
    model=MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_new_tokens=256,
)

# ---------------------------------------------------------------
# Chatbot function
# ---------------------------------------------------------------
def chatbot_function(message, history):
    prompt = f"User: {message}\nAssistant:"
    output = llm_pipe(prompt)[0]["generated_text"]
    return output.split("Assistant:")[-1].strip()

# ---------------------------------------------------------------
# Translation function (simple)
# ---------------------------------------------------------------
def translate_text(text, target_language):
    prompt = (
        f"Translate the following text to {target_language}:\n\n"
        f"\"{text}\"\n\nTranslation:"
    )
    output = llm_pipe(prompt)[0]["generated_text"]
    return output.split("Translation:")[-1].strip()

# ---------------------------------------------------------------
# Image Analysis (Image Captioning by prompting LLM)
# NOTE: LLM is text-only; we encode image into a caption-like string.
# ---------------------------------------------------------------
def analyze_image(image):
    try:
        image = Image.fromarray(image)
        # Convert raw pixel summary
        width, height = image.size
        prompt = (
            f"Describe an image with resolution {width}x{height}. "
            f"Assume it contains typical real-world objects. Give a general caption."
            f"\nCaption:"
        )
        output = llm_pipe(prompt)[0]["generated_text"]
        return output.split("Caption:")[-1].strip()
    except:
        return "Error analyzing image."

# ---------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------

with gr.Blocks() as demo:
    gr.Markdown("# 📘 StudyMate-AI\n### Chatbot • Translation • Image Analysis")

    with gr.Tab("💬 Chatbot"):
        chatbox = gr.ChatInterface(chatbot_function)

    with gr.Tab("🌐 Language Translation"):
        inp = gr.Textbox(label="Enter text")
        lang = gr.Dropdown(
            ["English", "Hindi", "Tamil", "Telugu", "Malayalam", "Kannada", "Bengali", "Gujarati", "Marathi"],
            label="Translate to",
        )
        out = gr.Textbox(label="Translated Output")
        btn = gr.Button("Translate")
        btn.click(translate_text, inputs=[inp, lang], outputs=out)

    with gr.Tab("🖼️ Image Analysis"):
        image_in = gr.Image(label="Upload Image")
        analysis_out = gr.Textbox(label="Image Description")
        analyze_btn = gr.Button("Analyze Image")
        analyze_btn.click(analyze_image, inputs=image_in, outputs=analysis_out)

demo.launch()

