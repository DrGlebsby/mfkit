"""Use the installed MFKit library for descriptor generation."""
from mfkit import featurize, all_chosen_features
DESCRIPTORS = list(all_chosen_features)
