# How to Build a Standalone Wan2.1 FusioniX App

This document provides a comprehensive guide for developers looking to extract the **Vace FusioniX 14B** model (from the **Wan2.1** family) and run it in a separate application.

## 1. Key Components

The generation process relies on three main parts within the repository:

1.  **Configuration File**: Defines the model architecture and default inference parameters.
    *   **Path**: `defaults/vace_14B_fusionix.json`

2.  **Model Handler**: A bridge that interprets the config file and loads the correct model class.
    *   **Path**: `models/wan/wan_handler.py`

3.  **Core Model Class**: The Python class containing the main inference logic.
    *   **Path**: `models/wan/any2video.py`
    *   **Class Name**: `WanAny2V`

## 2. Required Models & Files

The necessary model files are specified in the `query_model_files` function within `models/wan/wan_handler.py`. These files are downloaded from the Hugging Face repository **[DeepBeepMeep/Wan2.1](https://huggingface.co/DeepBeepMeep/Wan2.1)**.

*   **Main Diffusion Model**: The primary model file is determined by the configuration. For this setup, a common file for the `vace_14B` architecture is [`wan2.1_Vace_14B_mbf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/wan2.1_Vace_14B_mbf16.safetensors).
*   **VAE (Variational Autoencoder)**:
    *   [`Wan2.1_VAE.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/Wan2.1_VAE.safetensors)
*   **Text Encoders**:
    *   **UMT5**: [`models_t5_umt5-xxl-enc-bf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/umt5-xxl/models_t5_umt5-xxl-enc-bf16.safetensors) (or a [quantized version](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors)).
    *   **XLM-RoBERTa**: [`models_clip_open-clip-xlm-roberta-large-vit-huge-14-bf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/xlm-roberta-large/models_clip_open-clip-xlm-roberta-large-vit-huge-14-bf16.safetensors).
*   **Projection Model**:
    *   [`fantasy_proj_model.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/fantasy_proj_model.safetensors)
*   **Tokenizers**: Files are located in the [`xlm-roberta-large`](https://huggingface.co/DeepBeepMeep/Wan2.1/tree/main/xlm-roberta-large) and [`umt5-xxl`](https://huggingface.co/DeepBeepMeep/Wan2.1/tree/main/umt5-xxl) subdirectories.

## 3. Environment & Dependencies

*   **Python Version**: **Python 3.10** is required. This is specified in the `Dockerfile` and confirmed by a version check in the `requirements.txt` file for the `insightface` package.

*   **Core Dependencies**: All required Python packages are listed in `requirements.txt`.

*   **Attention Mechanism**: The project does **not** use `flash-attn`. It uses a different high-performance accelerator called **`SageAttention`**. It is installed directly from its [Git repository](https://github.com/thu-ml/SageAttention) as defined in the `Dockerfile`.

## 4. Performance Accelerators

The repository uses several techniques to speed up inference. Here’s a summary of what they are and their default status for the FusioniX model.

| Accelerator | Description | Default Status |
| :--- | :--- | :--- |
| **INT8 Quantization** | Reduces model size and speeds up computation by using 8-bit integers for the text encoders and transformer. | **On by default** |
| **Mixed Precision** | Uses `BFloat16` for model weights and computations, reducing memory usage and leveraging GPU Tensor Cores. | **On by default** |
| **Custom Caching** | `Tea Cache` and `Mag Cache` are custom strategies to reuse intermediate computations and skip denoising steps. | **On by default** |
| **SageAttention** | A high-performance attention mechanism used as an alternative to FlashAttention. | **On by default** |
| **`torch.compile`** | A PyTorch 2 feature that JIT-compiles the model into faster, optimized kernels. | **Off by default** |

**To enable `torch.compile`**, you must launch the application with the `--compile` command-line argument.

## 5. Code Execution Flow

The main application (`wgp.py`) uses the handler system to abstract away model loading. To replicate this, you would follow the logic embedded in the `wan_handler`.

### High-Level Code Example

This pseudo-code demonstrates how to load the model and prepare it for inference.

```python
import torch
from models.wan.wan_handler import family_handler
from shared.utils import files_locator as fl

# --- 1. Setup Parameters ---

# This corresponds to the "vace_14B_fusionix.json" config
model_type = "vace_14B_fusionix"
base_model_type = "vace_14B"

# Locate the main model file (assuming it's downloaded)
# For vace_14B, a typical filename would be "wan2.1_Vace_14B_mbf16.safetensors"
model_filename = fl.locate_file("wan2.1_Vace_14B_mbf16.safetensors")

# Get the model definition from the JSON file
# (In the actual code, this is loaded from the defaults/*.json files)
with open("defaults/vace_14B_fusionix.json", "r") as f:
    import json
    model_def = json.load(f)

# --- 2. Load the Model via the Handler ---

# Use the static `load_model` method from the family_handler class.
# This function handles the instantiation of the `WanAny2V` class from any2video.py
# Note: This automatically applies BF16 and INT8 quantization by default.
wan_model, pipe = family_handler.load_model(
    model_filename=model_filename,
    model_type=model_type,
    base_model_type=base_model_type,
    model_def=model_def,
    quantizeTransformer=False, # This is for saving a *new* quantized model, not for loading one.
    text_encoder_quantization="int8", # Default setting
    dtype=torch.bfloat16, # Default setting
    VAE_dtype=torch.float32
)

print("Model loaded successfully!")
print(f"Main class: {type(wan_model)}")
print("Pipeline components:", list(pipe.keys()))

# --- 3. Run Inference ---

# The `wan_model` object is now ready for inference.
# The actual generation is kicked off by the `process_video` method
# in the `wgp.py` script, which eventually calls a method on the `wan_model` object.
# A simplified call would look something like this:

# prompt = "a majestic landscape painting"
# num_inference_steps = 10
# guidance_scale = 1.0
# video_length = 81
# width, height = 832, 480

# result_video = wan_model.generate(
#     prompt=prompt,
#     num_inference_steps=num_inference_steps,
#     guidance_scale=guidance_scale,
#     video_length=video_length,
#     width=width,
#     height=height,
#     # ... other parameters from the JSON config
# )

# `result_video` would contain the generated video tensor.
```
