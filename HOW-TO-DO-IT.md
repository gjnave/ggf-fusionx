# How to Run Wan2.1 FusioniX

This document outlines the models and code required to run the "Wan2.1 FusioniX" model as found in the repository. The specific implementation is identified as **Vace FusioniX 14B** and belongs to the **Wan2.1** model family.

## 1. Key Components

The generation process relies on three main parts:

1.  **Configuration File**: Defines the model architecture and parameters.
2.  **Model Handler**: A bridge that loads the correct model based on the configuration.
3.  **Core Model Class**: The Python class that contains the main inference logic.

### Component Paths:

*   **Configuration File**: `defaults/vace_14B_fusionix.json`
*   **Model Handler**: `models/wan/wan_handler.py`
*   **Core Model Class File**: `models/wan/any2video.py` (contains the `WanAny2V` class)

## 2. Required Models & Files

The necessary model files are specified in the `query_model_files` function within `models/wan/wan_handler.py`. These files are downloaded from the Hugging Face repository **[DeepBeepMeep/Wan2.1](https://huggingface.co/DeepBeepMeep/Wan2.1)**.

The essential files are:

*   **Main Diffusion Model**: The primary model file is determined by the configuration. For this setup, a common file for the `vace_14B` architecture is [`wan2.1_Vace_14B_mbf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/wan2.1_Vace_14B_mbf16.safetensors).
*   **VAE (Variational Autoencoder)**:
    *   [`Wan2.1_VAE.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/Wan2.1_VAE.safetensors)
*   **Text Encoders**:
    *   **UMT5**: [`models_t5_umt5-xxl-enc-bf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/umt5-xxl/models_t5_umt5-xxl-enc-bf16.safetensors) (or a [quantized version](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors)).
    *   **XLM-RoBERTa**: [`models_clip_open-clip-xlm-roberta-large-vit-huge-14-bf16.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/xlm-roberta-large/models_clip_open-clip-xlm-roberta-large-vit-huge-14-bf16.safetensors).
*   **Projection Model**:
    *   [`fantasy_proj_model.safetensors`](https://huggingface.co/DeepBeepMeep/Wan2.1/resolve/main/fantasy_proj_model.safetensors)
*   **Tokenizers**: Files are located in the [`xlm-roberta-large`](https://huggingface.co/DeepBeepMeep/Wan2.1/tree/main/xlm-roberta-large) and [`umt5-xxl`](https://huggingface.co/DeepBeepMeep/Wan2.1/tree/main/umt5-xxl) subdirectories.

## 3. Code Execution Flow

The main application (`wgp.py`) uses the handler system to abstract away the model loading and execution. To replicate this for another project, you would follow the logic embedded in the `wan_handler`.

### High-Level Code Example

This pseudo-code demonstrates how to load the model and prepare it for inference, mimicking the process found in the repository.

```python
import torch
from models.wan.wan_handler import family_handler
from shared.utils import files_locator as fl

# --- 1. Setup Parameters ---

# This corresponds to the "vace_14B_fusionix.json" config
model_type = "vace_14B_fusionix" 
base_model_type = "vace_14B" 

# Locate the main model file (assuming it's downloaded)
# The actual filename is defined in the "URLs" section of the JSON configs.
# For vace_14B, a typical filename would be "wan2.1_Vace_14B_mbf16.safetensors"
model_filename = fl.locate_file("wan2.1_Vace_14B_mbf16.safetensors") 

# Get the model definition from the JSON file
# (In the actual code, this is loaded from the defaults/*.json files)
with open("defaults/vace_14B_fusionix.json", "r") as f:
    import json
    model_def = json.load(f)

# --- 2. Load the Model via the Handler ---

# Use the static `load_model` method from the family_handler class.
# This function handles the instantiation of the `WanAny2V` class.
wan_model, pipe = family_handler.load_model(
    model_filename=model_filename,
    model_type=model_type,
    base_model_type=base_model_type,
    model_def=model_def,
    quantizeTransformer=False, # Or True, depending on needs
    text_encoder_quantization="int8", # Or "bf16"
    dtype=torch.bfloat16,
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

This provides a complete overview of the components and logic needed to use the Wan2.1 FusioniX model.
