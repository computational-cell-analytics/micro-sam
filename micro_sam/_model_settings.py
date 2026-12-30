"""Default parameters per model.

The SAM1 tables keep the earlier settings of the `vit_*` models for the SAM1 backend.
The SAM2 tables hold the defaults of the `hvit_*` models for automatic instance segmentation (AIS)
and for automatic prompt generation (APG).
"""

# The settings for the instance segmentation widget with ais.
AIS_SETTINGS = {
    "vit_t_lm": {
        "center_distance_thresh": 0.5,
        "boundary_distance_thresh": 0.5,
        "distance_smoothing": 2.0,
        "min_size": 100,
    },
    "vit_b_lm": {
        "center_distance_thresh": 0.4,
        "boundary_distance_thresh": 0.5,
        "distance_smoothing": 2.0,
        "min_size": 100,
    },
    "vit_l_lm": {
        "center_distance_thresh": 0.4,
        "boundary_distance_thresh": 0.4,
        "distance_smoothing": 1.6,
        "min_size": 100,
    },
    "vit_h_lm": {
        "center_distance_thresh": 0.5,
        "boundary_distance_thresh": 0.5,
        "distance_smoothing": 1.4,
        "min_size": 100,
    },

    "vit_t_em_organelles": {
        "center_distance_thresh": 0.4,
        "boundary_distance_thresh": 0.5,
        "distance_smoothing": 1.2,
        "min_size": 100,
    },
    "vit_b_em_organelles": {
        "center_distance_thresh": 0.3,
        "boundary_distance_thresh": 0.4,
        "distance_smoothing": 1.2,
        "min_size": 100,
    },
    "vit_l_em_organelles": {
        "center_distance_thresh": 0.3,
        "boundary_distance_thresh": 0.4,
        "distance_smoothing": 1.2,
        "min_size": 100,
    },
    "vit_h_em_organelles": {
        "center_distance_thresh": 0.3,
        "boundary_distance_thresh": 0.4,
        "distance_smoothing": 1.2,
        "min_size": 100,
    }
}

# The settings for the instance segmentation widget with amg.
AMG_SETTINGS = {
    "vit_t_lm": {
        "pred_iou_thresh": 0.6,
        "stability_score_thresh": 0.65,
        "min_object_size": 100,
    },
    "vit_b_lm": {
        "pred_iou_thresh": 0.65,
        "stability_score_thresh": 0.7,
        "min_object_size": 100,
    },
    "vit_l_lm": {
        "pred_iou_thresh": 0.65,
        "stability_score_thresh": 0.73,
        "min_object_size": 100,
    },
    "vit_h_lm": {
        "pred_iou_thresh": 0.65,
        "stability_score_thresh": 0.7,
        "min_object_size": 100,
    },

    "vit_t_em_organelles": {
        "pred_iou_thresh": 0.75,
        "stability_score_thresh": 0.75,
        "min_object_size": 100,
    },
    "vit_b_em_organelles": {
        "pred_iou_thresh": 0.75,
        "stability_score_thresh": 0.75,
        "min_object_size": 100,
    },
    "vit_l_em_organelles": {
        "pred_iou_thresh": 0.8,
        "stability_score_thresh": 0.8,
        "min_object_size": 100,
    },
    "vit_h_em_organelles": {
        "pred_iou_thresh": 0.8,
        "stability_score_thresh": 0.8,
        "min_object_size": 100,
    },
}

# The settings for the nd segment widget.
ND_SEGMENT_SETTINGS = {
    "vit_t_lm": {
        "projection_mode": "box",
        "iou_threshold": 0.8,
        "box_extension": 0.025,
    },
    "vit_b_lm": {
        "projection_mode": "box",
        "iou_threshold": 0.8,
        "box_extension": 0.025,
    },
    "vit_l_lm": {
        "projection_mode": "box",
        "iou_threshold": 0.8,
        "box_extension": 0.025,
    },
    "vit_h_lm": {
        "projection_mode": "box",
        "iou_threshold": 0.8,
        "box_extension": 0.0025,
    },

    "vit_t_em_organelles": {
        "projection_mode": "single_point",
        "iou_threshold": 0.6,
        "box_extension": 0.025,
    },
    "vit_b_em_organelles": {
        "projection_mode": "single_point",
        "iou_threshold": 0.6,
        "box_extension": 0.025,
    },
    "vit_l_em_organelles": {
        "projection_mode": "single_point",
        "iou_threshold": 0.6,
        "box_extension": 0.025,
    },
    "vit_h_em_organelles": {
        "projection_mode": "single_point",
        "iou_threshold": 0.6,
        "box_extension": 0.025,
    }
}


# Defaults per model family and backbone, see `micro_sam.v2.postprocessing.default_postprocessing`.
# 'dense' is for neurite EM volumes, so only the cells models have it.
# All defaults are from the parameter searches for the Hiera-U decoders (2026-12), on the checkpoints
# hvit_t_cells (epoch 57), hvit_s_cells (epoch 70), hvit_l_cells (epoch 76), hvit_s_em_mito (epoch 89) and
# hvit_s_em_nuclei (epoch 61). 'sparse' is the winner of the search over the 2d or 3d tuning datasets of the family,
# scored with the seeds for unseeded border objects ('fill_unseeded' of `flow_instance_segmentation`). 'dense' is
# the winner over the six neurite tuning volumes (cremi, fafb, hemibrain, zebrafinch_j0126, liconn, xpress).
# 'dense_tem' is the 'tem' preset of 'dense' for neurites in serial-section TEM volumes: the winner over the two
# serial-section TEM tuning volumes (cremi, fafb). It merges more than 'dense' and has no boundary weight.
# The 'min_size' of 'dense' and 'dense_tem' is not from the search, and was checked on cremi only.
# The searches normalized the input between other percentiles than the 2nd and 98th of the library for the cells
# models (1st and 99.5th) and the nuclei model (0th and 98th).
DEFAULT_POSTPROCESSING = {
    "cells": {
        "hvit_t": {
            "sparse": {
                "2d": {
                    "foreground_threshold": 0.5, "density_threshold": 30.0, "min_size": 25,
                    "sigma": 0.15, "n_iter": 50, "dt": 1.0, "foreground_weight": 0.75,
                    "boundary_weight": 0.25,
                },
                "3d": {
                    "foreground_threshold": 0.5, "density_threshold": 120.0, "min_size": 500,
                    "sigma": 0.5, "n_iter": 50, "dt": 2.0, "foreground_weight": 0.9,
                    "boundary_weight": 1.0,
                },
            },
            "dense": {
                "beta": 0.4, "density_threshold": 2.0, "min_size": 100, "sigma": 0.5, "n_iter": 50, "dt": 0.5,
                "boundary_weight": 0.25,
            },
            "dense_tem": {
                "beta": 0.2, "density_threshold": 2.0, "min_size": 100, "sigma": 0.25, "n_iter": 25, "dt": 1.0,
            },
        },
        "hvit_s": {
            "sparse": {
                "2d": {
                    "foreground_threshold": 0.5, "density_threshold": 20.0, "min_size": 25,
                    "sigma": 0.5, "n_iter": 50, "dt": 1.0, "foreground_weight": 0.65,
                    "boundary_weight": 0.0, "boundary_mask_threshold": 0.5,
                },
                "3d": {
                    "foreground_threshold": 0.4, "density_threshold": 120.0, "min_size": 500,
                    "sigma": 0.5, "n_iter": 50, "dt": 2.0, "foreground_weight": 0.65,
                    "boundary_weight": 1.0,
                },
            },
            "dense": {
                "beta": 0.4, "density_threshold": 2.0, "min_size": 100, "sigma": 0.5, "n_iter": 12, "dt": 1.0,
                "boundary_weight": 0.25,
            },
            "dense_tem": {
                "beta": 0.2, "density_threshold": 2.0, "min_size": 100, "sigma": 0.5, "n_iter": 50, "dt": 1.0,
            },
        },
        "hvit_l": {
            "sparse": {
                "2d": {
                    "foreground_threshold": 0.5, "density_threshold": 50.0, "min_size": 50,
                    "sigma": 0.0324, "n_iter": 50, "dt": 2.0, "foreground_weight": 0.9,
                    "boundary_weight": 0.0, "boundary_mask_threshold": 0.5,
                },
                "3d": {
                    "foreground_threshold": 0.5, "density_threshold": 120.0, "min_size": 500,
                    "sigma": 0.5, "n_iter": 50, "dt": 2.0, "foreground_weight": 0.9,
                    "boundary_weight": 1.0,
                },
            },
            "dense": {
                "beta": 0.5, "density_threshold": 2.0, "min_size": 100, "sigma": 0.5, "n_iter": 50, "dt": 1.0,
                "boundary_weight": 0.25,
            },
            "dense_tem": {
                "beta": 0.2, "density_threshold": 2.0, "min_size": 100, "sigma": 0.5, "n_iter": 50, "dt": 1.0,
            },
        },
    },
    "em_mito": {
        "hvit_s": {
            "sparse": {
                "2d": {
                    "foreground_threshold": 0.4, "density_threshold": 125.0, "min_size": 100,
                    "sigma": 0.15, "n_iter": 200, "dt": 2.0, "foreground_weight": 0.5,
                    "boundary_weight": 0.0, "boundary_mask_threshold": 0.3,
                },
                "3d": {
                    "foreground_threshold": 0.4, "density_threshold": 240.0, "min_size": 2000,
                    "sigma": 0.15, "n_iter": 50, "dt": 1.0, "foreground_weight": 0.0,
                },
            },
        },
    },
    "em_nuclei": {
        "hvit_s": {
            "sparse": {
                "2d": {
                    "foreground_threshold": 0.2, "density_threshold": 65.0, "min_size": 50,
                    "sigma": 1.0, "n_iter": 100, "dt": 2.0, "foreground_weight": 0.0,
                },
                "3d": {
                    "foreground_threshold": 0.5, "density_threshold": 160.0, "min_size": 4000,
                    "sigma": 1.0, "n_iter": 50, "dt": 2.0, "foreground_weight": 0.0,
                    "boundary_weight": 0.25, "boundary_mask_threshold": 0.5,
                },
            },
        },
    },
}

# The (lower, upper) percentiles that the input of a model is normalized between, per model family, see
# `micro_sam.v2.util.default_norm_percentiles`. A model uses them for everything: the embeddings and with them
# interactive segmentation, tracking and classification, and automatic segmentation. The parameter searches for
# DEFAULT_POSTPROCESSING ran with these percentiles. A model without an entry, e.g. a SAM2 backbone, uses the
# 2nd and 98th percentile of the training.
DEFAULT_NORM_PERCENTILES = {
    "cells": (1.0, 99.5),
    "em_mito": (2.0, 98.0),
    "em_nuclei": (0.0, 98.0),
}

# Defaults per model family and backbone, see `micro_sam.v2.automatic_prompt_generation.default_prompt_generation`.
# The values are from the 2026-12 search with the Hiera-U decoders.
DEFAULT_PROMPT_GENERATION_PARAMETERS = {
    "cells": {
        "hvit_t": {
            "2d": {
                "foreground_threshold": 0.7, "candidate_threshold": 2.0, "n_iter": 50, "sigma": 1.0,
                "min_candidate_size": 4, "score_threshold": 0.4, "max_overlap": 0.5, "min_size": 25,
                "refinement": "boxes",
            },
            "3d": {
                "foreground_threshold": 0.6, "n_iter": 50, "candidate_threshold": (0.5, 5.0), "sigma": 1.0,
                "min_candidate_size": 4, "score_threshold": 0.4, "max_overlap": 0.3, "min_size": 400,
                "refinement": None,
            },
        },
        "hvit_s": {
            "2d": {
                "foreground_threshold": 0.8, "candidate_threshold": 1.0, "n_iter": 50, "sigma": 0.5,
                "min_candidate_size": 4, "score_threshold": 0.4, "max_overlap": 0.3, "min_size": 25,
                "refinement": "boxes",
            },
            "3d": {
                "foreground_threshold": 0.6, "n_iter": 50, "candidate_threshold": (0.25, 1.0, 5.0), "sigma": 0.25,
                "min_candidate_size": 1, "score_threshold": 0.6, "max_overlap": 0.3, "min_size": 100,
                "refinement": None,
            },
        },
        "hvit_l": {
            "2d": {
                "foreground_threshold": 0.5, "candidate_threshold": 2.0, "n_iter": 50, "sigma": 1.0,
                "min_candidate_size": 4, "score_threshold": 0.5, "max_overlap": 0.15, "min_size": 25,
                "refinement": "boxes",
            },
            "3d": {
                "foreground_threshold": 0.9, "n_iter": 50, "candidate_threshold": (0.5, 5.0), "sigma": 0.25,
                "min_candidate_size": 1, "score_threshold": 0.6, "max_overlap": 0.3, "min_size": 100,
                "refinement": "boxes",
            },
        },
    },
    "em_mito": {
        "hvit_s": {
            "2d": {
                "foreground_threshold": 0.3, "candidate_threshold": 2.0, "n_iter": 50, "sigma": 2.0,
                "min_candidate_size": 4, "score_threshold": 0.6, "max_overlap": 0.3, "min_size": 25,
                "refinement": "boxes",
            },
            "3d": {
                "foreground_threshold": 0.8, "n_iter": 50, "candidate_threshold": (0.25, 1.0, 5.0), "sigma": 1.0,
                "min_candidate_size": 4, "score_threshold": 0.6, "max_overlap": 0.15, "min_size": 25,
                "refinement": None,
            },
        },
    },
    "em_nuclei": {
        "hvit_s": {
            "2d": {
                "foreground_threshold": 0.4, "candidate_threshold": 2.0, "n_iter": 50, "sigma": 0.5,
                "min_candidate_size": 4, "score_threshold": 0.7, "max_overlap": 0.3, "min_size": 25,
                "refinement": "boxes",
            },
            "3d": {
                "foreground_threshold": 0.8, "n_iter": 50, "candidate_threshold": (2.0, 10.0), "sigma": 4.0,
                "min_candidate_size": 1, "score_threshold": 0.7, "max_overlap": 0.15, "min_size": 100,
                "refinement": "boxes",
            },
        },
    },
}
