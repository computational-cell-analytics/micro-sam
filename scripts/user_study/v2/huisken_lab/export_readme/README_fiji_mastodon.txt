Platynereis time-lapse 2.5 min: segmentation of nuclei and cells and tracking of the nuclei
==========================================================================================

Results of micro-sam2 for the time-lapse 'timelapse_2.5min' (86 time points, TL50 to TL475 in steps of 5, each
96 x 1024 x 1024 voxels in z, y, x; Ch1 = membranes, Ch2 = nuclei). This archive has the results only, not the
raw data.

Conventions
-----------
- The id of a nucleus is the id of its track. A track is one cell cycle: it starts when the nucleus is born and
  ends when it divides. The two daughters are new tracks.
- The id of a cell is the track id of its nucleus. A cell without a membrane between two nuclei (e.g. during a
  division) has the id of one of them.
- Frames count from 0: frame = (TL - 50) / 5.
- The tifs of the microscope have no voxel size. The label tifs have none either. The BigDataViewer file and the
  tracks use a voxel size of 1 x 1 x 6 (x, y, z) in pixel units; the 6 is our estimate from the shape of the
  embryo, not a value from the microscope.

Content
-------
fiji/
    nuclei_TL<t>.tif    the nuclei of time point TL<t>, 16 bit label image, value = track id
    cells_TL<t>.tif     the cells of time point TL<t>, 16 bit label image, value = track id of the nucleus
    Each tif has the size of 'img_TL<t>_Ch1.tif' / 'img_TL<t>_Ch2.tif' of the raw data and can be shown together
    with them, e.g. with Image > Color > Merge Channels, or with a label lookup table such as 'glasbey on dark'.
    The tifs are not compressed (200 MB each).

mastodon/
    platynereis_timelapse_2.5min_segmentation.xml / .h5
        The label images of all time points as BigDataViewer XML / HDF5 with two sources: nuclei and cells (the
        same label images as in 'fiji/'). Open the xml in Fiji with Plugins > BigDataViewer > Open XML/HDF5.
    platynereis_timelapse_2.5min_mamut.xml
        The tracks in the format of MaMuT / TrackMate, for the BigDataViewer file next to it. Mastodon imports
        this file ('import MaMuT project' in the Mastodon launcher) and shows the tracks on the label images of
        the xml / h5 in the same folder. One spot per nucleus and time point, with the track id as label and the
        radius of a sphere with the volume of the nucleus. All spots of a lineage are connected, also over the
        divisions. To see the tracks on the raw data, export the raw data as BigDataViewer XML / HDF5 with a
        voxel size of 1 x 1 x 6 and frame 0 = TL50; the positions of the spots are in these units.
    mastodon_spots.csv
        The same spots as a table: id, parent_id (the spot of the same nucleus at the time point before, or the
        last spot of the mother for the first spot of a daughter; -1 for none), label (track id), frame, x, y, z
        (z in the units of the BigDataViewer file: slice x 6) and radius.

tables/
    tracks.csv      one row per nucleus and time point: node_id, track_id, lineage_id (the id of the first track of
                    the lineage), t (frame), timepoint (TL), z, y, x (center in voxels), nucleus_volume (voxels),
                    radius, parent_node_id (as parent_id above, 0 for none)
    lineage.csv     one row per track: track_id, t_start, t_end (frames), timepoint_start, timepoint_end (TL),
                    parent_id (the track of the mother, 0 for none), lineage_id, generation (the number of
                    divisions since the first track of the lineage)

Numbers
-------
8,237 nuclei in 328 tracks and 38 lineages, 145 divisions. 37 lineages start at TL50, one at TL440.

Notes
-----
- A link between two spots can skip up to two time points.
- The cells are not tracked themselves, a cell is linked to a track through its nucleus.
- At TL300 and TL440 the nucleus channel is offset from the membrane channel by 5 to 6 pixels in y. The nuclei
  follow the nucleus channel, the cells the membrane channel.
- The borders between the 3 to 4 large inner cells and their neighbors are not stable over time.
