# 🎨 VAN GOGH Transformer

Vincent Van Gogh Transformer is an AI-powered image-to-image application that transforms standard portraits into masterpieces using a specialized LoRA for Stable Diffusion XL.


# Examples

> *(Exampl Image of a mountain)*  
> ![Example Image](realimage.jpg)

#### This image is converted to:

> *(Exampl Image of a mountain)*  
> ![Example Image](aigenimage.webp)

## 🚀 Features
- **SDXL Integration**: Leverages high-resolution generation with `stabilityai/stable-diffusion-xl-base-1.0`.
- **Custom LoRA**: Specifically tuned with the `jeromeshaiju/VANGOH-LORA` for distinct artistic strokes.
- **Memory Optimized**: Uses `fp16` precision, CPU offloading, and VAE tiling to run efficiently on GPUs with limited VRAM.
- **Interactive UI**: Built with Gradio for real-time adjustments of style strength and guidance.

## 🛠️ Requirements
- Python 3.8+
- NVIDIA GPU with CUDA support
- Libraries: `torch`, `diffusers`, `transformers`, `accelerate`, `gradio`, `safetensors`

