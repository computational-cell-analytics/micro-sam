Platynereis time-lapse 2.5 min: image data for Mastodon and BigDataViewer
=========================================================================

The raw data of the time-lapse 'timelapse_2.5min' (86 time points, TL50 to TL475 in steps of 5, each 96 x 1024 x
1024 voxels in z, y, x) in the format of BigDataViewer, to view it together with the segmentation and the tracks
of 'platynereis_timelapse_2.5min_fiji_mastodon.zip'. The values are the ones of the tifs of the microscope; the
voxel size and the frames are the ones of the segmentation and the tracks: 1 x 1 x 6 (x, y, z) in pixel units and
frame 0 = TL50, frame = (TL - 50) / 5.

Setup
-----
Put the files of this folder into the folder 'mastodon/' of 'platynereis_timelapse_2.5min_fiji_mastodon.zip',
next to 'platynereis_timelapse_2.5min_segmentation.h5'.

Content
-------
platynereis_timelapse_2.5min_raw.xml / .h5
    The raw data with two sources: 'membranes (Ch1)' and 'nuclei (Ch2)'. Open the xml in Fiji with
    Plugins > BigDataViewer > Open XML/HDF5. This file alone does not need the segmentation.
platynereis_timelapse_2.5min_raw_and_segmentation.xml / .h5
    One BigDataViewer data set with four sources: 'membranes (Ch1)', 'nuclei (Ch2)', 'nuclei' and 'cells' (the
    label images). The h5 is small: it only links to the data in 'platynereis_timelapse_2.5min_raw.h5' and in
    'platynereis_timelapse_2.5min_segmentation.h5', which have to be in the same folder.
platynereis_timelapse_2.5min_raw_and_segmentation_mamut.xml
    The tracks of 'platynereis_timelapse_2.5min_mamut.xml' for the data set with the four sources. Mastodon
    imports this file ('import MaMuT project' in the Mastodon launcher) and shows the tracks on the raw data and
    the label images.

Notes
-----
- The display range starts at 0 to 65535, which makes the raw data look dark. Change it in the brightness and
  color dialog of BigDataViewer / Mastodon (key 'S'), e.g. to 0 to 20000 for the membranes and 0 to 8000 for the
  nuclei.
- At TL300 and TL440 the nucleus channel is offset from the membrane channel by 5 to 6 pixels in y.
