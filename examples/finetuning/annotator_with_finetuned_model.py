import imageio.v3 as imageio

from micro_sam.sam_annotator import annotator


def run_annotator_with_finetuned_model():
    """Run the annotator with a finetuned micro-sam2 model.

    Run `finetune_hela.py` before you run this script. It trains the model and downloads the data.
    """
    # The last frame is part of the validation data, so the model was not trained on it.
    im = imageio.imread("./data/DIC-C2DH-HeLa.zip.unzip/DIC-C2DH-HeLa/01/t083.tif")

    # This checkpoint holds the finetuned model for interactive segmentation and for automatic segmentation.
    checkpoint_path = "./checkpoints/sam2_hela/best.pt"
    embedding_path = "./embeddings/embeddings-finetuned.zarr"

    # The annotator takes the weights that are not in the checkpoint from this model. For example, the checkpoint
    # of 'finetune_hela_instance_segmentation.py' does not hold the prompt encoder and the mask decoder.
    model_type = "hvit_t_cells"

    annotator(im, model_type=model_type, embedding_path=embedding_path, checkpoint_path=checkpoint_path)


def main():
    run_annotator_with_finetuned_model()


if __name__ == "__main__":
    main()
