import torch
import numpy as np
import random
from collections import deque
import torchvision.transforms as T
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader
import common
import image_utils

logger = common.create_logger()


class DataLoaderFactory:
    """Create and configure augmented datasets and DataLoaders."""

    def __init__(self, config, dataset):
        """Initialize the factory with training configuration and dataset."""
        self.config = config
        self.dataset = dataset

    def get_dataset(self):
        """Apply image augmentation and normalization transforms."""
        self.dataset.transform = T.Compose(
            [
                T.Lambda(
                    lambda img: (
                        T.ToPILImage()(img) if isinstance(img, np.ndarray) else img
                    )
                ),
                image_utils.Random90Rotation(),
                T.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.05,
                ),
                image_utils.normalize_transform(),
            ]
        )

        return self.dataset

    def get_dataloader(self) -> DataLoader:
        """Create a shuffled DataLoader using the configured batch size."""
        dataset = self.get_dataset()

        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )


class Visualizer:
    """Provide visualization utilities for image colorization results."""

    def debug_colorizer(
        self,
        real_image,
        gray_image,
        color_hint,
        colorized_image,
    ):
        """Display original, grayscale, color hint, and colorized images."""

        def prepare_image(image):
            """Convert an image tensor into a NumPy array for visualization."""
            if isinstance(image, torch.Tensor):
                image = image_utils.denormalize(image)
                image = image.detach().cpu()

                if image.ndim == 3 and image.shape[0] in (1, 3):
                    image = image.permute(1, 2, 0)

                image = image.numpy()

            return image

        class ImageDisplay:
            """Handle image rendering on Matplotlib axes."""

            @staticmethod
            def show(ax, image, title):
                """Display an image with its title and hidden axes."""
                image = prepare_image(image)

                # Handle single channel grayscale mapping for matplotlib
                if image.ndim == 3 and image.shape[2] == 1:
                    ax.imshow(image.squeeze(), cmap="gray")
                else:
                    ax.imshow(image)

                ax.set_title(title)
                ax.axis("off")

        image_display = ImageDisplay()

        # Pass individual axis elements from the subplots array
        _, axes = plt.subplots(1, 4, figsize=(24, 6), dpi=150)

        image_display.show(axes[0], real_image, "Original")
        image_display.show(axes[1], colorized_image, "Colorized Result")
        image_display.show(axes[2], gray_image, "Grayscale")
        image_display.show(axes[3], color_hint, "Color Hint")

        plt.tight_layout()
        plt.show()

        # Full-size result
        _, ax = plt.subplots(figsize=(8, 8))
        image_display.show(ax, colorized_image, "Colorized Result")
        plt.show()


class ColorizerTrainerBase:
    """Provide shared checkpoint and optimizer management for colorizer models."""

    def __init__(self, model, lr):
        """Initialize the model and learning rate."""
        self.model = model
        self.lr = lr

    def save_checkpoint(self):
        """Save model weights, optimizer state, and current training step."""
        logger.info(f"Save checkpoint: {self.checkpoint_path}")

        checkpoint = {
            "step": self.step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        torch.save(checkpoint, self.checkpoint_path)
        logger.info(f"Checkpoint saved: {self.checkpoint_path}")

    def load_or_init(self):
        """Load an existing checkpoint or initialize a new training session."""
        logger.info(f"\n:::Colorizer model:::\n")

        if os.path.exists(self.checkpoint_path):
            logger.info("Load model checkpoint")
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=common.DEVICE,
            )
            self.model.load_state_dict(checkpoint["model_state"])
        else:
            checkpoint = None

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=0.01,
        )

        if checkpoint:
            self.step = checkpoint["step"]
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])

            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.lr

            logger.info(f"Checkpoint loaded: {self.checkpoint_path}")
        else:
            logger.info("No checkpoint found — initialized new model and optimizer.")
            self.step = 0

        common.print_parameter_summary(self.model)
