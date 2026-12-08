"""Frozen segmentation proposal confirmed by grayscale wire trajectories."""

from .predict import confirm_from_image, gray_observation, predict

__all__ = ["confirm_from_image", "gray_observation", "predict"]
