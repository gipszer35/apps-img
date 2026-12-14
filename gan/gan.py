import torch
import torch.optim as optim
import torch.nn as nn
import os
import datetime
import sys
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch.optim as optim
import dataclasses
import yaml
from torch.utils.data import DataLoader
import torch.nn.functional as F
from contextlib import contextmanager


class Environment:
    """Initialize and manage the project environment."""

    _instance = None

    def __new__(cls):
        """Create a singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()

        return cls._instance

    def _initialize(self):
        """Configure project paths and import custom modules."""
        self.content_drive = "/content/drive"
        self.is_colab = "google.colab" in sys.modules

        if self.is_colab:
            self._mount_colab()
            self.root_dir = os.path.join(self.content_drive, "MyDrive")
            self.apps_img = os.path.join(self.root_dir, "apps-img")
            self.images_dir = os.path.join(self.root_dir, "images")
        else:
            self.root_dir = os.path.expanduser("~/work")
            self.apps_img = os.path.join(self.root_dir, "apps-img")
            self.images_dir = os.path.join(self.apps_img, "images", "images")

        self.work_dir = os.path.join(self.apps_img, "gan")

        # Update sys.path so Python knows where to look for imports
        sys.path.extend([self.root_dir, self.apps_img, self.work_dir])
        # Import the modules inside and inject them into the global namespace
        import common
        import image_utils

        globals()["common"] = common
        globals()["image_utils"] = image_utils

    def _mount_colab(self):
        """Mount Google Drive if necessary."""
        if not os.path.ismount(self.content_drive):
            from google.colab import drive

            drive.mount(self.content_drive)


# Triggers initialization, mounts drive, and injects global imports immediately.
# Custom library imports and directory accesses will fail if this is moved or removed.
Environment()


@dataclasses.dataclass(frozen=False)
class GanConfig:
    """Store GAN training and environment configuration."""

    # Environment paths
    work_dir: str
    images_dir: str
    content_drive: str

    # Training parameters
    batch_size: int
    num_channel: int
    beta: float
    epoch: int
    checkpoint_name: str

    # Image and latent dimensions
    image_size: int = 32
    input_size: int = 32
    latent_vector_size: int = 128
    generator_base: int = 256
    discriminator_base: int = 256

    # Training mode
    super_resolution: bool = False

    # Loss weights
    reconstruction_weight: float = 1.0

    # Learning rates: change these directly in the source
    lr_generator: float = 1e-4
    lr_discriminator: float = 1e-4

    # Optional dataset tracking parameters
    cropped_filename: str = None

    @classmethod
    def create(cls, **kwargs) -> "GanConfig":
        """Create configuration with environment defaults."""
        env = Environment()

        kwargs.update(
            {
                "work_dir": env.work_dir,
                "images_dir": env.images_dir,
                "content_drive": env.content_drive,
            }
        )

        kwargs.setdefault("batch_size", 64 if env.is_colab else 2)

        for field in dataclasses.fields(cls):
            if field.name not in kwargs and field.default is not dataclasses.MISSING:
                kwargs[field.name] = field.default

        return cls(**kwargs)

    @property
    def out_dir(self):
        """Return the output directory."""
        return os.path.join(self.work_dir, "out_dir")

    @property
    def checkpoint_path(self):
        """Return the checkpoint file path."""
        return os.path.join(self.out_dir, self.checkpoint_name)

    @property
    def cropped_images_path(self):
        """Return the cropped dataset file path."""
        filename = self.cropped_filename or f"cropped_{self.image_size}.pt"
        return os.path.join(self.out_dir, filename)


class StochasticResidualBlock(nn.Module):
    """Residual block with stochastic noise injection."""

    def __init__(self, channels, noise_sigma=0.03):
        """Initialize the convolutional layers."""
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            # Inject Gaussian noise using the dynamically provided sigma value
            common.GaussianNoise(sigma=noise_sigma),
            nn.GroupNorm(min(32, channels), channels),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(max(8, min(32, channels)), channels),
        )

    def forward(self, x):
        """Apply the residual connection."""
        return F.leaky_relu(
            x + self.block(x),
            negative_slope=0.2,
        )


class Generator(nn.Module):
    """Generate high-resolution images from input images or Gaussian noise."""

    def __init__(self, config):
        """Initialize the generator architecture."""
        super().__init__()
        self.config = config
        self.base = config.generator_base

        # Feature encoder
        self.input_conv = nn.Sequential(
            nn.Conv2d(
                config.num_channel,
                self.base // 2,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(max(8, min(32, self.base // 2)), self.base // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(
                self.base // 2,
                self.base,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(max(8, min(32, self.base)), self.base),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Determine the number of upsampling stages
        current_size = config.input_size
        stage_sizes = []

        while current_size < config.image_size:
            current_size *= 2
            stage_sizes.append(current_size)

        num_stages = len(stage_sizes)
        channels = self.base
        decoder_layers = []

        for _ in range(num_stages):
            next_channels = max(self.base // 2, channels // 2)

            decoder_layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(
                        channels,
                        next_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(min(32, next_channels), next_channels),
                    common.GaussianNoise(0.01),
                    nn.LeakyReLU(0.2, inplace=False),
                ]
            )

            channels = next_channels

            # Apply progressive refinement blocks using the helper function
            self.append_refinement_stage(decoder_layers, channels)

        # Fallback if input and output sizes are already equal (no upsampling needed)
        if num_stages == 0:
            self.append_refinement_stage(decoder_layers, channels)

        decoder_layers.extend(
            [
                nn.Conv2d(
                    channels,
                    config.num_channel,
                    kernel_size=3,
                    padding=1,
                ),
                nn.Tanh(),
            ]
        )

        self.decoder = nn.Sequential(*decoder_layers)

    def append_refinement_stage(self, layers, channels):
        """Append residual refinement blocks with progressive noise."""
        sigmas = [0.02, 0.01, 0.0]
        layers.extend(
            [StochasticResidualBlock(channels, noise_sigma=sigma) for sigma in sigmas]
        )

    def forward(self, x=None):
        """Generate an image from input or Gaussian noise."""
        if x is None:
            x = torch.randn(
                self.config.batch_size,
                self.config.num_channel,
                self.config.input_size,
                self.config.input_size,
                device=next(self.parameters()).device,
            )

        x = self.input_conv(x)
        return self.decoder(x)


class Discriminator(nn.Module):
    """Distinguish real images from generated images."""

    def __init__(self, config):
        """Initialize the discriminator architecture."""
        super().__init__()
        self.config = config
        self.base = config.discriminator_base

        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                common.GaussianNoise(0.1),
                nn.GroupNorm(min(32, out_channels), out_channels),
                nn.LeakyReLU(0.2, inplace=True),
            )

        channels = [
            max(self.base // 4, 32),
            max(self.base // 2, 32),
            self.base,
            self.base * 2,
            self.base * 2,
            self.base * 4,
            self.base * 4,
        ]

        layers = []
        in_channels = config.num_channel
        current_size = config.image_size

        for out_channels in channels:
            if current_size < 4:
                break

            layers.append(block(in_channels, out_channels))
            in_channels = out_channels
            current_size //= 2

        self.blocks = nn.Sequential(*layers)

        self.final = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 1),
        )

    def forward(self, x):
        """Return discriminator scores for the input images."""
        x = self.blocks(x)
        return self.final(x).view(-1)


class GanTrainer:
    """Manage GAN training, datasets, checkpoints, and evaluation."""

    def __init__(self, logger, config: GanConfig):
        """Initialize the trainer and its dependencies."""
        self.logger = logger
        self.config = config
        self.multi_loss_tracker = common.MultiLossTracker()
        self.image_manager = image_utils.ImageManager(
            logger,
            config.images_dir,
        )

        if not os.path.exists(self.config.out_dir):
            self.logger.info(f"Creating output directory: {self.config.out_dir}")
            os.makedirs(self.config.out_dir, exist_ok=True)

    @classmethod
    def from_yaml(
        cls,
        profile_name: str,
        logger,
        config_path: str = "config.yaml",
    ):
        """Create a trainer from a YAML configuration profile."""
        if not os.path.isabs(config_path):
            env = Environment()
            config_path = os.path.join(env.work_dir, config_path)

        with open(config_path, "r") as f:
            full_config = yaml.safe_load(f)

        profile_dict = full_config["trainers"][profile_name]
        config = GanConfig.create(**profile_dict)

        for key, value in vars(config).items():
            logger.info("Config: %s = %s", key, value)

        return cls(logger=logger, config=config)

    @staticmethod
    def save_gan_checkpoint(model_g, opt_g, model_d, opt_d, path):
        """Save generator, discriminator, and optimizer states."""
        checkpoint = {
            "G": model_g.state_dict(),
            "opt_G": opt_g.state_dict(),
            "D": model_d.state_dict(),
            "opt_D": opt_d.state_dict(),
        }
        torch.save(checkpoint, path)

    @staticmethod
    def load_gan_checkpoint_if_exists(
        model_g,
        opt_g,
        model_d,
        opt_d,
        path,
    ):
        """Load model and optimizer states if a checkpoint exists."""
        if os.path.isfile(path):
            checkpoint = torch.load(path)
            model_g.load_state_dict(checkpoint["G"])
            opt_g.load_state_dict(checkpoint["opt_G"])
            model_d.load_state_dict(checkpoint["D"])
            opt_d.load_state_dict(checkpoint["opt_D"])

            print(f"Loaded checkpoint from {path}")
        else:
            print(f"No checkpoint found at {path}, skipping load.")

    @staticmethod
    @contextmanager
    def eval_mode(model):
        """Temporarily switch a model to evaluation mode."""
        was_training = model.training
        model.eval()

        try:
            yield
        finally:
            if was_training:
                model.train()

    def resize_to_input(self, images):
        """Resize images to the configured input dimensions."""
        return nn.functional.interpolate(
            images,
            size=(
                self.config.input_size,
                self.config.input_size,
            ),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )

    def prepare_cropped_image_dataloader(self):
        """Prepare a dataloader from cached cropped images."""
        self.logger.info("Creating dataset and preparing dataloader...")
        self.logger.info(f"{self.config.cropped_images_path}")

        self.image_manager.cache_images_from_image_dataset(
            self.config.cropped_images_path,
            self.config.image_size,
        )

        images = torch.load(
            self.config.cropped_images_path,
            map_location="cpu",
        )

        transform = transforms.Compose(
            [
                image_utils.Random90Rotation(),
                transforms.Normalize(
                    mean=[0.5] * self.config.num_channel,
                    std=[0.5] * self.config.num_channel,
                ),
            ]
        )

        dataset = image_utils.ImageManager.CachedImageDataset(
            images,
            transform=transform,
        )

        self.logger.info(
            f"Dataloader successfully initialized with {len(dataset)} samples."
        )

        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

    def prepare_cifar_dataloader(self):
        """Prepare a dataloader using the cached CIFAR100 dataset."""
        self.logger.info("Preparing datasets and dataloader")

        cifar_cache_path = os.path.join(
            self.config.out_dir,
            "cifar100_dataset.pt",
        )

        if os.path.exists(cifar_cache_path):
            self.logger.info(f"Loading CIFAR100 dataset from cache: {cifar_cache_path}")
            cifar_dataset = torch.load(
                cifar_cache_path,
                weights_only=False,
            )
        else:
            self.logger.info("CIFAR100 dataset not found in cache, creating new...")
            cifar_dataset = image_utils.cifar100_dataset()

            torch.save(cifar_dataset, cifar_cache_path)
            self.logger.info(f"Saved CIFAR100 dataset to: {cifar_cache_path}")

        datasets = [
            cifar_dataset,
            # image_utils.cropped_dataset(self.config.images_dir, 32),
        ]

        dataloader = image_utils.mixed_dataloader(
            datasets,
            self.config.batch_size,
        )

        self.logger.info(
            f"Dataloader preparation finished: "
            f"{len(dataloader)} batches, "
            f"batch_size={self.config.batch_size}"
        )

        return dataloader

    def print_losses(self, loss_d, loss_real, loss_fake, loss_g):
        """Log current and average generator and discriminator losses."""
        avg_loss_d = self.multi_loss_tracker.calculate_loss("loss_d", loss_d)
        avg_loss_real = self.multi_loss_tracker.calculate_loss(
            "loss_real",
            loss_real,
        )
        avg_loss_fake = self.multi_loss_tracker.calculate_loss(
            "loss_fake",
            loss_fake,
        )
        avg_loss_g = self.multi_loss_tracker.calculate_loss("loss_g", loss_g)

        self.logger.info(
            f"D Loss: {loss_d.item():.4f} (avg: {avg_loss_d:.4f}) | "
            f"Real: {loss_real.item():.4f} (avg: {avg_loss_real:.4f}) | "
            f"Fake: {loss_fake.item():.4f} (avg: {avg_loss_fake:.4f})"
        )

        self.logger.info(f"G Loss: {loss_g.item():.4f} (avg: {avg_loss_g:.4f})")

    def random_batch_crop(self, real_full):
        """Randomly crop a batch of images to the configured size."""
        full_height = real_full.size(2)
        full_width = real_full.size(3)
        target_size = self.config.image_size

        # Calculate the maximum possible start indices to avoid out-of-bounds
        max_h = full_height - target_size
        max_w = full_width - target_size

        h_start = torch.randint(0, max_h + 1, (1,)).item()
        w_start = torch.randint(0, max_w + 1, (1,)).item()

        # Perform zero-copy slicing on the GPU
        return real_full[
            :,
            :,
            h_start : h_start + target_size,
            w_start : w_start + target_size,
        ]

    def train(self):
        """Train the GAN using adversarial and reconstruction losses."""
        generator = Generator(self.config).to(common.DEVICE)
        discriminator = Discriminator(self.config).to(common.DEVICE)

        criterion = nn.BCEWithLogitsLoss()
        reconstruction_criterion = image_utils.SRLoss(perceptual_weight=0.1)

        optimizerD = optim.Adam(
            discriminator.parameters(),
            lr=self.config.lr_discriminator,
            betas=(self.config.beta, 0.999),
        )

        optimizerG = optim.Adam(
            generator.parameters(),
            lr=self.config.lr_generator,
            betas=(self.config.beta, 0.999),
        )

        dataloader = self.prepare_cropped_image_dataloader()

        GanTrainer.load_gan_checkpoint_if_exists(
            generator,
            optimizerG,
            discriminator,
            optimizerD,
            self.config.checkpoint_path,
        )

        self.logger.info("Generator")
        common.print_parameter_summary(generator)

        self.logger.info("Discriminator")
        common.print_parameter_summary(discriminator)

        i = -1

        for epoch in range(self.config.epoch):
            for batch in dataloader:
                i += 1
                images = batch if isinstance(batch, (tuple, list)) else batch

                # Move the original full-size images to the GPU
                real_full = images.to(common.DEVICE)

                # Efficiently crop the entire batch using the standalone function
                real = self.random_batch_crop(real_full)

                batch_size = real.size(0)

                if self.config.super_resolution:
                    # Downscale the cropped image to config.input_size
                    real_lr = self.resize_to_input(real)
                    fake = generator(real_lr)
                else:
                    fake = generator()

                # Train discriminator
                optimizerD.zero_grad(set_to_none=True)

                # Discriminator sees the dynamically cropped target size
                out_real = discriminator(real)
                out_fake = discriminator(fake.detach())

                loss_real = criterion(
                    out_real,
                    torch.ones_like(out_real),
                )
                loss_fake = criterion(
                    out_fake,
                    torch.zeros_like(out_fake),
                )

                loss_d = 0.5 * (loss_real + loss_fake)
                loss_d.backward()
                optimizerD.step()

                # Train generator
                optimizerG.zero_grad(set_to_none=True)

                out = discriminator(fake)
                loss_adv = criterion(
                    out,
                    torch.ones_like(out),
                )

                if self.config.super_resolution:
                    loss_reconstruction = reconstruction_criterion(
                        fake,
                        real,
                    )
                    loss_g = (
                        loss_adv
                        + self.config.reconstruction_weight * loss_reconstruction
                    )
                else:
                    loss_reconstruction = torch.zeros(
                        (),
                        device=common.DEVICE,
                    )
                    loss_g = loss_adv

                loss_g.backward()
                optimizerG.step()

                # Log progress and save checkpoints
                if i % 300 == 0:
                    with (
                        torch.no_grad(),
                        self.eval_mode(generator),
                        self.eval_mode(discriminator),
                    ):
                        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                        self.logger.info(
                            f"Time: {now} | "
                            f"Epoch [{epoch + 1}/{self.config.epoch}] | "
                            f"Step [{i}/{len(dataloader)}]"
                        )

                        self.print_losses(
                            loss_d,
                            loss_real,
                            loss_fake,
                            loss_g,
                        )

                        if self.config.super_resolution:
                            avg_reconstruction = self.multi_loss_tracker.calculate_loss(
                                "loss_reconstruction",
                                loss_reconstruction,
                            )

                            weighted_reconstruction = (
                                self.config.reconstruction_weight
                                * loss_reconstruction.item()
                            )

                            self.logger.info(
                                f"Reconstruction Loss (Raw): "
                                f"{loss_reconstruction.item():.4f} "
                                f"(avg: {avg_reconstruction:.4f}) | "
                                f"Weight: "
                                f"{self.config.reconstruction_weight:.4f} | "
                                f"Weighted Total: "
                                f"{weighted_reconstruction:.4f}"
                            )

                        GanTrainer.save_gan_checkpoint(
                            generator,
                            optimizerG,
                            discriminator,
                            optimizerD,
                            self.config.checkpoint_path,
                        )

                        image_utils.show_image_eval(
                            "real",
                            real,
                            loss_real,
                            image_size=self.config.image_size,
                        )

                        image_utils.show_image_eval(
                            "fake",
                            fake.detach(),
                            loss_fake,
                            image_size=self.config.image_size,
                        )

                        image_utils.display_images(
                            fake.detach(),
                            image_size=self.config.image_size,
                        )

        self.logger.info("Training GAN done.")


if __name__ == "__main__":
    logger = common.create_logger()

    gan_trainer = GanTrainer.from_yaml(
        profile_name="gan_256_from_noise",
        logger=logger,
    )

    gan_trainer.train()
