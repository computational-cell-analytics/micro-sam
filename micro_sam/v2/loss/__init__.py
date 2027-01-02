"""The loss functions to train the SAM2 models and their decoders."""

from .directed_distance_based import DirectedDistanceLoss  # noqa
from .semantic_loss import CustomCombinedLoss  # noqa
