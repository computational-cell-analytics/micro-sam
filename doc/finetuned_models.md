# Finetuned Models

We provide the original SAM2 models and the μSAM2 models, which are finetuned on microscopy data.
`micro_sam` downloads a model automatically the first time you use it.

In the [annotation tools](#annotation-tools), you can select the model in the embedding menu: the `Model` dropdown selects the kind of model, and the `Model Size` dropdown (in the `Embedding Settings`) selects its size.

In the [CLI](#using-the-command-line-interface-cli) and the [python library](#using-the-python-library), select the model with the `model_type` parameter (`-m` in the CLI), which is a single name composed of the model size and the kind of model, for example `hvit_t_cells`.

## Available Models

We provide the following models (`Model` dropdown name in brackets):
- The original SAM2 models (`Natural Images`): `hvit_t`, `hvit_s` and `hvit_l`. The letter after `hvit` is the size of the image encoder: tiny, small or large. These models support interactive segmentation and automatic mask generation (AMG), but not AIS or APG, because they have no decoder.
- The μSAM2 models for cells and nuclei in light microscopy and neurites in electron microscopy, in 2d and 3d (`Microscopy`): `hvit_t_cells`, `hvit_s_cells` and `hvit_l_cells`.
- The base size, `hvit_b` and `hvit_b_cells`, is only available in the object and pixel classification tools.
- The μSAM2 model for mitochondria in electron microscopy (`Mitochondria (EM)`): `hvit_s_em_mito`.
- The μSAM2 model for nuclei in electron microscopy (`Nuclei (EM)`): `hvit_s_em_nuclei`.

The μSAM2 models support interactive segmentation and [all automatic segmentation methods](#apg) (AMG, AIS and APG). The default model is `hvit_l_cells`. The models are on [Hugging Face](https://huggingface.co/computational-cell-analytics/micro-sam).

## Choosing a Model

As a rule of thumb:
- Use the `Microscopy` models (`hvit_*_cells`) for segmenting cells or nuclei in light microscopy and neurites in electron microscopy, in 2d and 3d.
    - `hvit_l_cells` is the default and the most accurate, especially for automatic segmentation. The smaller models (`hvit_s_cells`, `hvit_t_cells`) are faster and need less memory and compute time.
- Use `hvit_s_em_mito` for segmenting mitochondria and `hvit_s_em_nuclei` for segmenting nuclei in electron microscopy.
- For other use-cases, try one of the μSAM2 models first, or one of the original SAM2 models (`hvit_s`, `hvit_l`) for interactive segmentation.
- If none of the models works well enough for your data, finetune a model on your own data, see [training your own model](#training-your-own-model).

## Models of the Previous Version

The SAM1 models of the previous version of `micro_sam` are still available in the `micro_sam.v1` subpackage, the `micro_sam v1` command line tools and the object and pixel classification tools:
- The original Segment Anything models: `vit_h`, `vit_l`, `vit_b` and `vit_t` (from [MobileSAM](https://arxiv.org/abs/2306.14289)).
- The light microscopy models from [Segment Anything for Microscopy](https://www.nature.com/articles/s41592-024-02580-4): `vit_l_lm`, `vit_b_lm` and `vit_t_lm` (on [Hugging Face](https://huggingface.co/computational-cell-analytics/micro-sam)).
- The electron microscopy models from [Segment Anything for Microscopy](https://www.nature.com/articles/s41592-024-02580-4): `vit_l_em_organelles`, `vit_b_em_organelles` and `vit_t_em_organelles` (on [Hugging Face](https://huggingface.co/computational-cell-analytics/micro-sam)).
- The medical imaging model from [MedicoSAM](https://doi.org/10.1109/TMI.2025.3644811): `vit_b_medical_imaging` (on [Hugging Face](https://huggingface.co/computational-cell-analytics/medico-sam)).
- The histopathology models from [PathoSAM](https://proceedings.mlr.press/v301/griebel26a.html): `vit_h_histopathology`, `vit_l_histopathology` and `vit_b_histopathology` (on [Hugging Face](https://huggingface.co/computational-cell-analytics/patho-sam)).

The light microscopy and electron microscopy models are also available in the [BioImage.IO Model Zoo](https://bioimage.io/#/): [vit_l_lm](https://bioimage.io/#/artifacts/idealistic-rat), [vit_b_lm](https://bioimage.io/#/artifacts/diplomatic-bug), [vit_t_lm](https://bioimage.io/#/artifacts/faithful-chicken), [vit_l_em_organelles](https://bioimage.io/#/artifacts/humorous-crab), [vit_b_em_organelles](https://bioimage.io/#/artifacts/noisy-ox) and [vit_t_em_organelles](https://bioimage.io/#/artifacts/greedy-whale).

The ViT-Huge models from [the μSAM publication](https://www.nature.com/articles/s41592-024-02580-4) are on Zenodo: [vit_h_lm](https://doi.org/10.5281/zenodo.11117559) and [vit_h_em_organelles](https://doi.org/10.5281/zenodo.11117495). `micro_sam` does not download them automatically.
