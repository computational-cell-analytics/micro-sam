# Using `micro_sam` on BAND

BAND is a service of EMBL Heidelberg in the German Network for Bioinformatics Infrastructure (de.NBI). It gives you access to a virtual desktop for image analysis. It is free to use, and `micro_sam` is installed there.

**NOTE**: We will update `micro_sam` on BAND and this page to μSAM2 soon.

Follow these steps to start `micro_sam` on BAND. The screenshots show an older version of `micro_sam`. The names in the menus can be different, depending on the version on BAND.

## Start BAND
- Go to https://bandv1.denbi.uni-tuebingen.de/ or to the second site https://band.vm.fedcloud.eu/, and click **Login**. If you are a new user, you must register for BAND. You need a Google account to sign up. NOTE: The "Launch Desktops" window appears after a few seconds.
- Launch a BAND desktop with sufficient resources. Make sure that you select a GPU. The settings in the image below are a good choice.
- Click **GO TO DESKTOP** in the **Running Desktops** menu, as the screenshot below shows.

<img src="https://github.com/user-attachments/assets/2e615769-b176-4ced-9507-99553aafb1c1" width="1000"/>

## Start `micro_sam` in BAND
- Select **Applications -> Image Analysis -> microSAM** (see screenshot)
![image](https://github.com/user-attachments/assets/f1e7af0d-5cc6-442d-95c7-9010f5996e2a)

- This opens the napari GUI, where you select the images and the annotation tools (see screenshot). NOTE: This can take a few minutes.
<img src="https://github.com/user-attachments/assets/23296589-be8d-4f9f-9a38-92d5eea60541" width="1000"/>

- Use the **Segmentation Annotator** first to test if the tool works.
  - Open an example image with `File` -> `Open Sample` -> `Segment Anything for Microscopy` -> `HeLa 2d example data` (see screenshot)
  <img src="https://github.com/user-attachments/assets/ac259787-6238-4b68-8739-48a62f169913" width="1000"/>
- Then select `Plugins` -> `Segment Anything for Microscopy` -> `Segmentation Annotator` (`Annotator 2d` in older versions) to start the tool.
<img src="https://github.com/user-attachments/assets/3062e723-6fe0-48f7-835f-663be7d78b87" width="1000"/>

## Transferring data to BAND

Use a cloud storage, e.g. ownCloud, Dropbox or Google Drive, to copy data to and from BAND. Copy and paste is different in BAND. You need it, for example, to open a link on BAND:
- Select the text on your computer and copy it with `Ctrl + C`.
- Go to the browser window with BAND and press `Ctrl + Shift + Alt`. This opens a side window. Paste your text there with `Ctrl + V`.
- Select the text in this window and copy it with `Ctrl + C`.
- Close the side window with `Ctrl + Shift + Alt` and paste the text in BAND with `Ctrl + V`.

The video below shows how to copy a link from ownCloud and how to download the data on BAND with copy and paste:

https://github.com/computational-cell-analytics/micro-sam/assets/4263537/825bf86e-017e-41fc-9e42-995d21203287
