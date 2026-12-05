# apps-img

Learning and experimenting with image generation, computer vision, and deep learning.

This repository contains several independent projects exploring different approaches to image processing and generative modeling using PyTorch.

Most projects are designed to run both locally and in Google Colab. Shared Python modules are used across repositories to avoid code duplication. Supporting both environments requires additional import-path configuration, which makes the import mechanism a little more complex.

## Projects

* **`autoencoder`** – Experiments with autoencoder architectures and image representation learning.
* **`colorizer`** – Grayscale-to-RGB image reconstruction using u-net, grayscale image and color hint.
* **`dit`** – Experiments with Diffusion Transformers (DiT) for image generation.
* **`gan`** – Experiments with Generative Adversarial Networks.
* **`vae`** – Experiments with Variational Autoencoders.

Each project has its own implementation and training workflow.


## Shared Utilities

The following Python modules provide reusable functionality across projects.

### `common.py`

A shared utility module used across all `apps-*` repositories. It provides common functionality, including:

- Model checkpoint saving and loading.
- Model parameter summaries.
- Logging.
- Learning rate scheduling and other training-related utilities.

### `image_utils.py`

An image-specific utility module used by projects within `apps-img`. It provides functionality for:

- Image normalization and transformations.
- Image loading, cropping, and dataset preparation.
- CIFAR-10 and CIFAR-100 dataset loading.
- Custom image reconstruction and perceptual losses.
- Image visualization and evaluation.
- Image and latent-space caching.
- PyTorch datasets and data loaders.
- Diffusion-related utilities, including beta schedules and timestep embeddings.

## Notes

* Projects may differ in their implementation status.
* Training data, model checkpoints, and generated files are not included in this repository. Project results and generated images are presented separately in HTML pages.
