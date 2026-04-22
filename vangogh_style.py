
import torch
from diffusers import AutoPipelineForImage2Image
import gradio as gr


# 2. Load the SDXL Model with memory optimizations
print("Loading model... this may take 1-2 minutes.")
pipe = AutoPipelineForImage2Image.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
)



# 3. Apply Memory Fixes (Crucial for GPU)
pipe.enable_model_cpu_offload() 
pipe.enable_vae_tiling()     




pipe.load_lora_weights("jeromeshaiju/VANGOH-LORA", weight_name="vangoh.safetensors")
print("Model & LoRA Loaded Successfully!✅")

#TRANSFORMER
def transform(input_image, strength, guidance):
    # Resize to 1024x1024 for SDXL stability
    input_image = input_image.resize((1024, 1024)).convert("RGB")

    prompt = f"a professional portrait in vangoh_style, cinematic, high detail, masterpiece"
    negative_prompt = "blurry, distorted, low quality, photorealistic, raw photo"

    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=input_image,
        strength=strength,      
        guidance_scale=guidance, 
        num_inference_steps=30
    ).images[0]

    return output

# WEB INTERFACE
with gr.Blocks() as demo:
    gr.Markdown(f"# 🎨 Vincent van Gogh Transformer")

    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Upload Photo")
            style_strength = gr.Slider(0.1, 0.9, value=0.6, label="Style Strength")
            guidance_scale = gr.Slider(1.0, 15.0, value=7.5, label="Guidance Scale")
            submit_btn = gr.Button("Generate Van Gogh Version", variant="primary")

        with gr.Column():
            img_output = gr.Image(label="Result")

    submit_btn.click(
        fn=transform,
        inputs=[img_input, style_strength, guidance_scale],
        outputs=img_output
    )

demo.launch(share=True, debug=True)

