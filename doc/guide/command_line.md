## The most important commands {#cli-overview}

```bash
# Open a tool directly on your data
micro_sam annotator segmentation -i image.tif
micro_sam annotator tracking -i timeseries.tif
micro_sam annotator pixel-classification -i image.tif
micro_sam annotator object-classification -i image.tif -s segmentation.tif
micro_sam annotator batch -i images/ -o results/ --task segmentation

# Segment or track images without napari
micro_sam inference segmentation -i image.tif -o segmentation.tif
micro_sam inference tracking -i timeseries.tif -o tracking_result/

# Compute the embeddings one time, and open the tool with them
micro_sam precompute-embeddings -i image.tif -e embeddings.zarr
micro_sam annotator segmentation -i image.tif -e embeddings.zarr

# Finetune on your own images and labels
micro_sam train -i images/ --image_key '*.tif' -l labels/ --label_key '*.tif' --mode joint
```
