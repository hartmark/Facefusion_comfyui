# FaceFusion ComfyUI (Unofficial)

![FaceFusion ComfyUI Demo](assets/Timeline%201.gif)

Advanced face swapping for ComfyUI with **local ONNX inference** - no API required!

## Fork status and tested backends

The original upstream, `huygiatrng/Facefusion_comfyui`, appears inactive or unavailable:
both its repository and maintainer profile return 404 as of 2026-12-01. No replacement
upstream has been verified. This fork preserves the existing implementation and local fixes.

The maintainer has verified the deployed integration on **CPU and AMD GPUs**. Use an
ONNX Runtime build and execution provider matching your hardware; the CUDA-oriented
dependency defaults are not an AMD installation recipe. The deployed setup includes
the fork's provider-selection and ONNX Runtime installation fixes.

## 🚀 Quick Start

### Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hartmark/Facefusion_comfyui.git
cd Facefusion_comfyui
python -m pip install -r requirements.txt
# Install ONE ONNX Runtime build for your hardware if none is installed.
# CPU: python -m pip install onnxruntime
```

Restart ComfyUI. The pinned engine appears under `FaceFusion/3.9.2`; legacy
nodes remain under their existing categories. Keep an existing accelerated
ONNX Runtime build when installing the requirements.

### Basic Usage

1. Add "Load Image" nodes for source (face) and target (body) images
2. Add **"FF 3.9.2: Swap Face (Image)"**
3. Connect the source and target images; select a provider or use `auto`
4. Choose model: `hyperswap_1c_256` (recommended)
5. Connect to "Preview Image" and run!

First use downloads the selected models; subsequent processing is local.
The older API nodes keep their `api_token: -1` local mode.

---

## 📋 Main Nodes

### Face Swapping

- **FaceFusionLatestImage** - Pinned FaceFusion 3.9.2 image engine
- **FaceFusionCompareImage** - Compare presets on identical targets
- **SwapFaceImage** - Basic legacy image face swap
- **AdvancedSwapFaceImage** - Full control with the legacy image engine
- **AdvancedSwapFaceVideo** - Video face swapping with parallel processing
- **DeepSwapFaceImage** - DeepFaceLive `.dfm` model support (single images and batches)
- **FaceSwapApplier** - Swap specific detected faces

### Detection & Tools

- **FaceDetectorNode** - Detect and analyze faces
- **FaceDataVisualizer** - Debug tool showing detected faces
- **PixelBoostNode** - Configure pixel boost settings

---

## Pinned FaceFusion 3.9.2 engine (node package 1.4.0)

The **FF 3.9.2: Swap Face (Image)** node adds the official upstream image engine,
pinned to release `3.9.2`, commit `decc6c9d8f8e014878624452c6e8fe208726b4ec`.
Its unmodified source and license are in `vendor/facefusion-3.9.2/`.
The original nodes retain their existing implementation and workflow schemas.

The node runs **inside ComfyUI's process**, using its installed ONNX Runtime,
just like the legacy image nodes. Compatible detector, landmark, mask and swapper
sessions are reused across images. The existing ComfyUI memory hooks release
both legacy and 3.9.2 sessions on explicit model unload. Under GPU pressure,
the 3.9.2 GPU cache is reclaimed before moving Torch weights to RAM; CPU-only
classifier sessions and their score cache remain warm. The node does not unconditionally
offload the text encoder, sampler or VAE before a swap. No background worker or
idle timeout is involved. On cold GPU session creation it requests 6 GiB of
headroom through ComfyUI's normal memory manager, trying the smaller resident
models before evicting the largest (the measured default pipeline
peaks near 5 GiB); unused Torch allocator cache is released first. Cached images
do not repeat this reservation. Optional models can require more memory.

The engine supports AlphaFace, HRFFA landmarks, Pixel Boost, the mask presets
below, optional GFPGAN/CodeFormer/GPEN enhancement and LivePortrait expression
restoration. Target batches use the first source face; `many` processes every
detected target face. Calls and memory cleanup are serialized because upstream
uses shared state. Changing provider, model directory or model assets invalidates
cached sessions. Model hashes are checked on first use and after asset changes;
unchanged assets do not require hashing again for every image.

Install `requirements.txt` plus **one** ONNX Runtime distribution suitable for
your hardware. Importing this node pack no longer installs or uninstalls packages.
Existing ROCm/CUDA/CPU installations are preserved. In particular, do not replace
a working `onnxruntime-rocm` build with `onnxruntime-gpu` (which targets NVIDIA).
Upstream's own dependency pins are recorded for provenance and are not installed
automatically. The AMD compatibility path uses the existing ROCm 1.22.1 runtime;
this is not a claim that every newer ONNX Runtime build supports ROCm.

Models are downloaded on demand into `ComfyUI/models/facefusion-3.9.2/` and
validated against upstream hash files. First use includes downloads and session
startup; allow it to finish. Choose a provider explicitly to test CPU or AMD;
`auto` prefers an available ROCm/CUDA/CoreML/DirectML provider, otherwise CPU.
`migraphx` is explicit because model compilation and compatibility differ.
Provider availability does not guarantee every model can execute on that provider;
errors are surfaced instead of silently returning an unchanged image.
An image with zero detected target faces passes through unchanged and is
reported as `no_target_faces`; a missing source face remains an error.

Image processing requires `curl` for bounded, atomic model downloads. On a slow
network model mount, the optional ignored file `facefusion-runtime.json` beside
`facefusion_engine.py` can set `{"model_directory": "/absolute/local/model/cache"}`.
`FACEFUSION_MODEL_DIRECTORY` overrides that path. Copies in a local cache undergo
the same upstream hash checks; no changes to the shared model mount are needed.
Content analysis always runs on CPU to bound GPU memory; detection, landmarks,
recognition and swapping use the selected provider. Identical classifier inputs
reuse raw scores in a six-entry cache, while upstream thresholds run every time.
For compatibility with the deployed ORT 1.22 ROCm build and newer MIOpen,
HRFFA and LivePortrait sessions use basic graph optimizations. This avoids
extended-fusion workspace errors observed in the AMD test suite. Other model
sessions retain their normal optimization level.

**FF 3.9.2: Compare Presets (Image)** evaluates a JSON list of image-node options
against the same targets, reusing model sessions within that request. For example:

```json
[{"mask_preset":"occlusion"},{"mask_preset":"full"},{"mask_preset":"full-preserve-mouth"}]
```

Outputs are ordered by target image, then preset. `measurements_json` identifies
successful and failed presets and records processing times and newly initialized session
providers. A failed preset does not silently become an unchanged image.
Per-preset processing time includes detection, swapping and postprocessing,
including their lazy session initialization. Asset validation/download, content
analysis, Python startup and queue delay are excluded; measure complete graph
latency separately.
Session reuse preserves classifier raw-score caching and invalidates face
landmarks when detector/landmarker settings change. It does not share state
with the main ComfyUI process.

For hands, start with `occlusion`. For an open mouth, tongue or jewelry, compare
`preserve-mouth` and `full-preserve-mouth` against `full` with enhancement off.
Pixel Boost increases the number of inference tiles; 1024 is not necessarily a
better result for every input. Evaluate identity, occlusion and mouth details
separately before choosing a production preset. The upstream content analysis
remains active in the new engine.

---

## ⚙️ Legacy Node Parameters

### api_token
- `-1` = Local inference (default) ✅ No internet required
- `your_token` = API mode (requires internet)

### face_swapper_model
**13 models available** - All auto-download on first use:
- `hyperswap_1c_256` ⭐ Recommended - best quality/speed
- `hyperswap_1a_256`, `hyperswap_1b_256` - HyperSwap variants
- `ghost_1_256`, `ghost_2_256`, `ghost_3_256` - Apache-2.0 license (commercial OK)
- `hififace_unofficial_256` - High fidelity faces
- `inswapper_128_fp16` ⚡ Fastest for RTX GPUs
- `inswapper_128` - Standard InsightFace
- `blendswap_256` - Good blending quality
- `simswap_256`, `simswap_unofficial_512` - SimSwap variants
- `uniface_256` - Uniform face handling

### pixel_boost
- `256x256` - Fast, basic quality
- `512x512` ⭐ Recommended - good balance
- `768x768` - Better quality, slower
- `1024x1024` - Best quality, slowest

### face_mask_blur
- `0.0-1.0` - Controls edge blending
- `0.3` ⭐ Default - natural blending

### Face Mask Types (Multi-Select)

You can enable **multiple mask types** at once! Masks are combined to create precise face boundaries.

| Mask Type | Option | Description |
|-----------|--------|-------------|
| **Box** | `use_box_mask` ✅ | Rectangular mask with blur around face edges (default ON) |
| **Occlusion** | `use_occlusion_mask` | Detects occlusions (hands, hair, objects covering face) - requires `face_occluder_model` |
| **Area** | `use_area_mask` | Masks specific face areas using landmarks |
| **Region** | `use_region_mask` | Semantic segmentation of face parts - requires `face_parser_model` |

#### face_mask_areas (for Area mask)
Comma-separated list of areas:
- `upper-face` - Forehead and upper face
- `lower-face` - Chin and jaw area  
- `mouth` - Mouth region only
- Example: `upper-face,lower-face,mouth` (default - full face)

#### face_mask_regions (for Region mask)
Comma-separated list of regions:
- `skin` - Face skin only
- `left-eyebrow`, `right-eyebrow` - Eyebrows
- `left-eye`, `right-eye` - Eyes
- `glasses` - Glasses area
- `nose` - Nose
- `mouth` - Mouth area
- `upper-lip`, `lower-lip` - Lips
- Example: `skin,nose,mouth,upper-lip,lower-lip` (default)

#### face_mask_padding
Edge padding for box mask: `top,right,bottom,left`
- Example: `5,5,5,5` - 5% padding on all sides
- Default: `0,0,0,0`

#### Recommended Mask Combinations

| Use Case | Masks | Notes |
|----------|-------|-------|
| **Standard swap** | Box only ✅ | Fast, good for most cases |
| **Hands/objects near face** | Box + Occlusion | Preserves hands covering face |
| **Precise face boundary** | Box + Region | Better edge handling with hair |
| **Mouth preservation** | Box + Region (`skin,nose`) | Keeps original mouth |
| **All masks (`full`)** | Box + Occlusion + Region | Selective regions; compare identity and detail preservation |

These are starting points, not a universal quality ranking. Region masks are
semantic predictions: check the actual result around hands, teeth, tongues and
piercings. Mouth preservation keeps more of the target identity around the lips.
Enhancement and expression restoration can change those details again.

### face_selector_mode
- `one` - Single face (use face_position to select)
- `many` - All detected faces
- `reference` - Match faces similar to reference image

### sort_order
- `large-small` ⭐ Biggest face first
- `left-right`, `top-bottom` - Spatial sorting
- `best-worst` - By detection confidence

---

## 🎯 Example Workflows

### Simple Swap
```
Source Image → Advanced Swap Face ← Target Image → Preview
             (api_token: -1)
```

### Batch Processing (Multiple Images)
```
Source Image → Advanced Swap Face ← Load Image Batch → Preview
             (automatically processes all)
```

### With Face Detection
```
Target → Face Detector → Visualize (debug)
              ↓
Source → Face Swap Applier → Preview
```

### Video Swap
```
Source Image → Advanced Swap Video ← Target Video
             (max_workers: 8)
                    ↓
               Save Video
```

### Smart Batch Handling

All image swapper nodes **automatically detect and handle**:
- ✅ Single image (shape: [1, H, W, 3])
- ✅ Batch of images (shape: [N, H, W, 3])
- ✅ Image lists from Load Image Batch nodes
- ✅ Returns same format as input

**Example:** Feed 10 images → Get 10 swapped images back!

### DeepFaceLive DFM models

1. Create or download a DeepFaceLive-compatible `.dfm` model.
2. Place it in `models/deep_swapper/` (subfolders are supported).
3. Restart ComfyUI so the model appears in **FF: Deep Swap Face (DFM)**.
4. Use `morph` when the selected DFM model exposes a morph input. Models
   without that input safely ignore the value.

DFM models are identity-specific, so this node does not require a source image.

### EXR and HDR image sequences

Local image and video swapping now uses a clipped SDR proxy only for ONNX
inference, then applies the swap delta back to the original float tensor.
Negative values and highlights above `1.0` therefore survive unchanged outside
the swapped region instead of wrapping to black during `uint8` conversion.

---

## 🔧 Common Settings

### For Speed
- Model: `inswapper_128_fp16`
- Pixel Boost: `256x256` or `512x512`
- A supported GPU provider, such as CUDA or ROCm

### For Quality
- Model: `hyperswap_1c_256` or `simswap_unofficial_512`
- Pixel Boost: `768x768` or `1024x1024`
- Blur: `0.3-0.5`

### For Video
- Model: `hyperswap_1c_256`
- Pixel Boost: `512x512`
- Max Workers: `4-8`

---

## 🛠️ Troubleshooting

### No Faces Detected
- Lower `score_threshold` to 0.3-0.4
- Check image quality and lighting
- Ensure face is clearly visible

### Out of Memory
- Lower `pixel_boost` (256×256 or 512×512)
- Use smaller model (`inswapper_128_fp16`)
- Process fewer faces (`mode='one'`)

### Slow Performance
- Select an available GPU provider and matching ONNX Runtime build
- Use faster model (`inswapper_128_fp16`)
- Lower pixel boost resolution

### Models Won't Download
- Check internet connection
- Verify disk space (~500MB per model)
- Manual download: https://github.com/facefusion/facefusion-assets/releases/

---

## 📦 Models

Models auto-download to: `custom_nodes/Facefusion_comfyui/models/`

Available models (~100-500MB each):
- hyperswap_1a/1b/1c_256
- inswapper_128, inswapper_128_fp16
- blendswap_256, simswap_256, simswap_unofficial_512
- uniface_256

Face detection: scrfd_2.5g (~3MB), arcface_w600k_r50 (~166MB)

---

## 🎓 Tips

- **Start with defaults** - They work well for most cases
- **Use local mode** (api_token: -1) - It's faster and private
- **GPU makes a huge difference** - 10-50× faster than CPU
- **Adjust blur** - Higher values (0.4-0.6) for smoother blending
- **Match angles** - Source and target faces should face similar directions
- **Batch processing** - Feed multiple images at once, get all results automatically
- **Use Load Image Batch** - Perfect for processing folders of images

### Mask Selection Tips
- **Hands near face?** → Enable `use_occlusion_mask` with `face_occluder_model: xseg_1`
- **Hair blending issues?** → Enable `use_region_mask` with `face_parser_model: bisenet_resnet_34`
- **Want original mouth?** → Use Region mask with `face_mask_regions: skin,nose,left-eye,right-eye`
- **Processing speed priority?** → Use only Box mask (default)

---

## 📝 Local vs API

| Feature | Local (api_token: -1) | API (with token) |
|---------|----------------------|------------------|
| Internet | Not required | Required |
| Speed | Fast with GPU | Depends on connection |
| Privacy | Complete | Processed remotely |
| Cost | Free | May have limits/costs |
| Quality | Full pixel boost | Limited options |

**Recommendation:** Use local mode (default) for best results!

---

## 🔗 Links

- **FaceFusion**: https://github.com/facefusion/facefusion
- **Models**: https://github.com/facefusion/facefusion-assets/releases/
- **API**: https://facefusion.io (optional)

---

## 📄 License

Respect model licenses:
- InsightFace models: Non-commercial use
- Face swapper models: Check vendor licenses

---

## 🆘 Support

- Report issues on GitHub
- Check console output for errors
- Enable debug mode by uncommenting print statements in code

---

**Happy Face Swapping! 🎭✨**
