# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
`micro_sam` (v2) is a tool for interactive and automatic microscopy segmentation, tracking, and classification built on Segment Anything 2 (SAM2), with legacy SAM1 support in `micro_sam.v1`.
The GUI is built as a napari plugin.

## Common Commands

### Code Quality
```bash
# Lint with flake8. This is the only linter. Do not use ruff, black, or any other formatter.
flake8 --max-line-length=120 --per-file-ignores="__init__.py:F401" micro_sam/
```

### Tests
```bash
# Run all tests (very slow; run only relevant test files/markers for what you develop).
pytest

# SAM2 + annotator suite (default CI suite on all OSes)
pytest -m "not v1"

# SAM1 suite
pytest -m "v1"
```

## Code Architecture

### Module Organization

**Shared Core (`micro_sam/`):**
- `util.py` - Device management, checkpoints, embeddings I/O, NMS/mask merging, data signatures, preprocessing helpers
- `_cli.py` - Click CLI entry point (`micro_sam ...`, including `annotator`, `inference`, `train`, `precompute-embeddings`, `v1`)
- `_io.py`, `_selection.py`, `_provenance.py`, `_model_settings.py`, `_triton_guard.py`, `_vendored.py` - I/O, OME-Zarr axis selection, provenance, guards
- `precompute_state.py` - Embedding and automatic-segmentation decoder state precomputation and caching
- `object_classification.py`, `pixel_classification.py`, `classical_features.py`, `upsampling.py` - Feature extraction and random-forest classification
- `prompt_generators.py` - Prompt sampling for interactive training
- `sample_data.py`, `visualization.py` - Sample datasets and visualization helpers
- `models/` - Shared PEFT building blocks (`peft.py`) and Vision Foundation Model encoders (`vfm.py`, e.g. DINOv2/v3, UNI, SAM3)

**SAM v2 (`micro_sam/v2/` - primary backend):**
- Uses Hiera backbones (`hvit_t`, `hvit_s`, `hvit_b`, `hvit_l` and finetuned `hvit_*_cells` / `hvit_*_organelles`)
- `v2/util.py` - Model registry, loading, tiling defaults, embedding computation
- `v2/normalization.py`, `v2/postprocessing.py`, `v2/batched_inference.py` - Normalization, postprocessing, multi-GPU / VRAM-batched inference
- `v2/prompt_based_segmentation.py`, `v2/prompt_based_tracking.py` - 2D/3D interactive segmentation and 3D+T tracking
- `v2/automatic_segmentation.py`, `v2/automatic_prompt_generation.py`, `v2/instance_segmentation.py`, `v2/semantic_segmentation.py` - AMG, AIS, APG, and semantic segmentation
- `v2/models/` - `_video_predictor.py`, `hiera_u.py`, `peft_sam2.py`, `segmentation_decoder.py`
- `v2/training/` - `training.py`, `sam2_trainer.py`, `joint_sam2_trainer.py`, `decoder_training.py`, `loaders.py`, `util.py`
- `v2/datasets/`, `v2/loss/`, `v2/transforms/`, `v2/bioimageio/`, `v2/evaluation/`

**SAM v1 (`micro_sam/v1/` - legacy SAM1 backend):**
- Uses ViT backbones (`vit_t`, `vit_b`, `vit_l`, `vit_h` and finetuned `vit_*_lm`, `vit_*_em_organelles`, etc.)
- `v1/util.py`, `v1/inference.py`, `v1/prompt_based_segmentation.py`, `v1/automatic_segmentation.py`, `v1/instance_segmentation.py`, `v1/multi_dimensional_segmentation.py`
- `v1/models/` - `build_sam.py`, `peft_sam.py`, `sam_3d_wrapper.py`, `simple_sam_3d_wrapper.py`
- `v1/training/` - `sam_trainer.py`, `joint_sam_trainer.py`, `semantic_sam_trainer.py`, `simple_sam_trainer.py`, `trainable_sam.py`, `training.py`, `util.py`
- `v1/bioimageio/`, `v1/evaluation/`

**Napari UI (`micro_sam/sam_annotator/`):**
- `_annotator.py` - Base classes (`_AnnotatorBase`, `_ClassifierBase`) with napari layer/widget/keybinding setup
- `annotator.py`, `annotator_tracking.py` - 2D/3D segmentation and tracking annotators
- `object_classifier.py`, `pixel_classifier.py` - Interactive object and pixel classifiers
- `batch_annotator.py`, `_batch.py`, `_batch_classification.py` - Multi-image batch annotation workflows
- `_state.py` - Singleton `AnnotatorState` (predictor, embeddings, decoder, tracking/classifier state)
- `_widgets.py`, `util.py`, `_titles.py`, `_tooltips.py` - Qt/magicgui widgets and napari helpers

### Key Architectural Patterns

**Three Automatic Segmentation Modes:**
1. **AMG (Automatic Mask Generator)** - Grid-based prompting; no decoder required (`mode="amg"`).
2. **AIS (Instance Segmentation with Decoder)** - Decoder-based distance/boundary/foreground prediction (`mode="ais"`).
3. **APG (Automatic Prompt Generator)** - Default for SAM2; decoder-derived prompts + iterative SAM2 refinement (`mode="apg"`).

All modes support tiling for large images via `tile_shape` and `halo`.

**SAM v1 vs v2 vs VFM Routing:**
- Model type prefix determines backend: `hvit_*` -> SAM v2 (`micro_sam.v2`), `vit_*` -> SAM v1 (`micro_sam.v1`), DINO/UNI/SAM3 -> `micro_sam.models.vfm`.
- `util._get_sam_model()` and `util.get_embedding_function()` dispatch by `model_type`.

**State Management:**
- `AnnotatorState` is a singleton shared across annotators.
- Background batch preparation uses `AnnotatorState.prepare_state(...)` on a staging instance and commits on the main thread via `apply_prepared_state(...)`.

### Testing Guidelines

- Use Google-style docstrings for new code
- Write unit tests for new functionality
- GUI tests should use `make_napari_viewer_proxy` fixture
- Mark slow tests: `@pytest.mark.slow`
- Mark GUI tests: `@pytest.mark.gui`
- Mark SAM1 (`vit_*`) tests: `@pytest.mark.v1`

### Environment Variables

- `PYTORCH_ENABLE_MPS_FALLBACK` - Enabled in `micro_sam/__init__.py` for Apple Silicon MPS fallback
