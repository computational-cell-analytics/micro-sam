## Models at a glance {#models-overview}

*The entries of the Model dropdown*

| In the widget | Names | Use it for |
| --- | --- | --- |
| **Microscopy** | `hvit_l_cells` (default), `hvit_s_cells`, `hvit_t_cells` | Cells and nuclei in light microscopy, and neurites in electron microscopy, in 2d and 3d. Larger models are more accurate. |
| **Natural Images** | `hvit_l`, `hvit_s`, `hvit_t` | The original SAM2 models. In the annotation tools, they only support interactive segmentation. AMG is available in the command line and in python. |
| **Mitochondria (EM)** | `hvit_s_em_mito` | Mitochondria in electron microscopy. |
| **Nuclei (EM)** | `hvit_s_em_nuclei` | Nuclei in electron microscopy. |

The object and pixel classifier also offer the base size: `hvit_b` and `hvit_b_cells`.

## Examples {#models-examples}

*Select a model in the command line*

```bash
# Segment cells with the default model
micro_sam inference segmentation -i image.tif -o segmentation.tif

# Segment cells with a smaller and faster model
micro_sam inference segmentation -i image.tif -o segmentation.tif -m hvit_t_cells

# Segment mitochondria in electron microscopy
micro_sam inference segmentation -i image.tif -o segmentation.tif -m hvit_s_em_mito

# Open the segmentation annotator with the model for nuclei in electron microscopy
micro_sam annotator segmentation -i image.tif -m hvit_s_em_nuclei
```
