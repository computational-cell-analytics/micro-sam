# Example for model finetuning

This folder contains example scripts that show how to finetune a micro-sam2 model on your own data and how to use the finetuned model:
- `finetune_hela.py`: Finetune the model for interactive and automatic segmentation, with `micro_sam.v2.training.train_joint_sam2`. It trains the model for interactive segmentation and the decoder for automatic segmentation (AIS and APG) jointly. The two parts share the image encoder.
- `finetune_hela_instance_segmentation.py`: Finetune the model only for automatic instance segmentation (AIS and APG), with `micro_sam.v2.training.train_automatic`. It trains the image encoder and the decoder, but not the prompt encoder and the mask decoder for interactive segmentation.
- `annotator_with_finetuned_model.py`: Use the finetuned model in the annotator.

The folder `advanced` contains examples for more specific use cases:
- `finetune_hela_semantic_segmentation.py`: Finetune the model for semantic segmentation, with `micro_sam.v2.training.train_semantic`, and predict the classes with the finetuned model.
- `finetune_lucchi_3d_instance_segmentation.py`: Finetune the model for automatic instance segmentation on 3d patches of a volume, with `micro_sam.v2.training.train_automatic`, and segment the held-out slices with the finetuned model.
- `finetune_hela_lora.py`: Finetune the model for interactive and automatic segmentation, with LoRA in the image encoder. The pretrained weights of the image encoder stay frozen.

The scripts save the best checkpoint in `./checkpoints/<name>/best.pt`. You can use it in these ways:
- For the annotator, pass it as `checkpoint_path`.
- For automatic segmentation, pass it as `checkpoint` to `micro_sam.v2.automatic_segmentation.get_predictor_and_segmenter`.
- For semantic segmentation, use it with `micro_sam.v2.semantic_segmentation`.
