# Community Data Submissions

We want to improve the μSAM2 models with more diverse microscopy data.
For this, we collect data where the current models do not work well, and we need your help.

You can submit data to us if the current models do not work well for your task, but you annotated data and finetuned a model successfully. We then use your data to train the next version of our microscopy models.

## Submit your data

Create an [issue on GitHub](https://github.com/computational-cell-analytics/micro-sam/issues/new/choose) or a post on [image.sc](https://forum.image.sc/) and:
- Use the title "Data submission for micro_sam: ..." ("..." should be a title for your data, e.g. "cells in brightfield microscopy")
    - On [image.sc](https://forum.image.sc/) use the tag `micro-sam`.
- Briefly describe your data and add an image that shows the microscopy data and the segmentation masks you have.
- Make sure to describe:
    - The imaging modality and the structure(s) that you segmented.
    - The `micro_sam` model that you used to finetune and to segment the data.
        - You can also submit data that you did not segment with `micro_sam`, if you have sufficient annotations.
    - The number of images and annotations that you can submit, and how you created the annotations.
        - Submit at least 5 images / 100 annotated objects, so that the data has an effect on the training. If you are not sure that you have enough data, create the issue / post and we discuss the details.
    - The data format of your images and annotations. We recommend `tif` images or `ome.zarr` files.
- State that you agree to share the data for training (see also the next section).
- Make sure that you have the permission to share the data, and that it does not contain personal information, for example of patients.

## After the submission

After you create the post / issue, we check if your data is suitable. If it is not, we discuss with you how to extend it. Then:
- We share an agreement for data sharing. See [the **draft**](https://docs.google.com/document/d/1X3VOf1qtJ5WtwDGcpGYZ-kfr3E2paIEquyuCtJnF_I0/edit?usp=sharing).
- You choose how you want to submit / publish your data.
    - Share it under a CC0 license. We use the data for re-training. We also make it publicly available when the next model versions are available.
    - Share it for training with the option to publish it later. Use this, for example, if you want to publish the data only together with your publication. We use the data for re-training, but do not make it freely available yet. We ask you periodically if we can publish your data.
    - Share it for training only. We re-train the model on it, but do not make it publicly available. We only publish general information about it, for example the type of microscopy data.
- We encourage you to choose the first option (CC0).
- After you agree to these terms, we send you a link to upload your data.
