## Examples {#apg-examples}

*Select the method in the command line*

```bash
# AIS, the default
micro_sam inference segmentation -i image.tif -o segmentation.tif --engine ais

# APG
micro_sam inference segmentation -i image.tif -o segmentation.tif --engine apg

# AMG, here with an original SAM2 model
micro_sam inference segmentation -i image.tif -o segmentation.tif --engine amg -m hvit_l
```
