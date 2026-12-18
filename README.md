# KosmischeCovers

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/%F0%9F%A4%97%20Diffusers-%E2%89%A50.24-yellow)](https://github.com/huggingface/diffusers)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-kilbey1%2Fstoner--psych--lora-orange)](https://huggingface.co/kilbey1/stoner-psych-lora)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/evemcgivern/KosmischeCovers/badge)](https://scorecard.dev/viewer/?uri=github.com/evemcgivern/KosmischeCovers)
[![Model downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fkilbey1%2Fstoner-psych-lora%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=model%20downloads&logo=huggingface&logoColor=white)](https://huggingface.co/kilbey1/stoner-psych-lora)
[![Last commit](https://img.shields.io/github/last-commit/evemcgivern/KosmischeCovers)](https://github.com/evemcgivern/KosmischeCovers/commits/main)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Security policy](https://img.shields.io/badge/security-policy-green)](SECURITY.md)

KosmischeCovers is an open-source machine learning project that generates psychedelic album cover art inspired by the 1970s German "kosmische" (cosmic) rock movement. It covers the full pipeline: dataset preparation, data augmentation, model training, and inference with a fine-tuned Stable Diffusion model. It is for researchers, artists, and hobbyists interested in generative art, music culture, and AI.

## Samples

Images generated during training with the prompt
`psychedelic stoner rock album cover, trippy, cosmic, detailed artwork` (30 steps).

| Epoch 1 | Epoch 5 | Epoch 10 |
| :---: | :---: | :---: |
| <img src="docs/samples/sample_epoch_1.png" width="250" alt="Sample after epoch 1"> | <img src="docs/samples/sample_epoch_5.png" width="250" alt="Sample after epoch 5"> | <img src="docs/samples/sample_epoch_10.png" width="250" alt="Sample after epoch 10"> |

These three images live in this repo, so you can see them without a Hugging Face account. The full set of ten is on the [model page](https://huggingface.co/kilbey1/stoner-psych-lora/tree/main/samples), which needs approved access (see [Pretrained model](#pretrained-model)).

## Key features

- Optional automated download of album cover datasets from public music databases
- Data augmentation to expand and diversify training images
- Hardware-aware training for NVIDIA GPUs, Apple Silicon, and CPUs
- Fine-tuning of Stable Diffusion v1.5 through its cross-attention layers
- Scripts for training, validation, and inference

## Pretrained model

The trained model is at [`kilbey1/stoner-psych-lora`](https://huggingface.co/kilbey1/stoner-psych-lora) on Hugging Face.

The model is **gated**: open the model page, sign in, and click **Request access**. Access is approved by hand, so it can take a while. Once approved, log in locally and load it:

```bash
huggingface-cli login
```

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "kilbey1/stoner-psych-lora",
    safety_checker=None,
).to("cuda")  # or "mps" / "cpu"

image = pipe("psychedelic stoner rock album cover, cosmic artwork", num_inference_steps=30).images[0]
image.save("cover.png")
```

If you would rather not wait, train your own with the steps below.

<img src="docs/diagrams/model-access.svg" alt="Flowchart: choose the gated pretrained model (request access, wait for approval, log in) or train your own; both paths load a model and generate a cover." width="800">

## Scripts

| Script | What it does |
| --- | --- |
| `trainer.py` | Augments the original album covers into a larger training set |
| `dataloader.py` | Loads the images for training (batch size, workers, transforms) |
| `training.py` | Fine-tunes Stable Diffusion v1.5 with cross-attention training |
| `test.py` | Checks the image files and prints their properties |
| `api_test.py` | Tests the connection to the Hugging Face API with your credentials |
| `fetcher/downloader.py` | **Optional.** Downloads album covers from Discogs and MusicBrainz using `fetcher/krautrock_list.csv`. Skip it if you already have your own covers. |

## Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/evemcgivern/KosmischeCovers.git
   cd KosmischeCovers
   ```

2. **Create an environment and install dependencies**

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Create the data directories**

   ```bash
   mkdir -p data/album_covers data/augment/train data/augment/validation
   ```

4. **Add your tokens (optional)**

   Copy `.env.example` to `.env` and fill in what you need. `.env` is git-ignored, so never commit it.

   ```bash
   cp .env.example .env
   ```

   - `HF_TOKEN`: Hugging Face token, for loading the gated model.
   - `DISCOGS_TOKEN`: Discogs personal access token, only for `fetcher/downloader.py`. Create one at <https://www.discogs.com/settings/developers>.

## Train your own model

<img src="docs/diagrams/training-pipeline.svg" alt="Pipeline: album covers are augmented by trainer.py, split into train and validation sets, verified with test.py, then training.py fine-tunes Stable Diffusion v1.5 and saves the model and epoch samples." width="800">

1. **Add album covers.** Put your images in `data/album_covers`.
2. **Augment them.**

   ```bash
   python trainer.py
   ```

3. **Create the validation set.** Move about 20% of the images from `data/augment/train` to `data/augment/validation`.
4. **Check the dataset.**

   ```bash
   python test.py
   ```

5. **Train.**

   ```bash
   python training.py
   ```

   Samples are written to `models/stoner-psych-lora/samples/` after each epoch.

## Settings

### `trainer.py`

| Setting | Meaning | Default |
| --- | --- | --- |
| `INPUT_DIR` | Original album covers | `data/album_covers` |
| `OUTPUT_DIR` | Augmented images | `data/augment/train` |
| `AUG_PER_IMAGE` | Augmentations per original image | `5` |

### `dataloader.py`

| Setting | Meaning | Default |
| --- | --- | --- |
| `BATCH_SIZE` | Images processed at once | `2` |
| `NUM_WORKERS` | Parallel file-loading threads | `2` |

Crop size, normalization, and other preprocessing are also set here.

### `training.py`

| Setting | Meaning | Default |
| --- | --- | --- |
| `model_id` | Base model to fine-tune | `runwayml/stable-diffusion-v1-5` |
| `output_dir` | Where the trained model is saved | `models/stoner-psych-lora` |
| `num_epochs` | Training epochs | `10` |
| `learning_rate` | Learning rate | `1e-4` |
| `lora_rank`, `lora_alpha` | Adaptation strength | `4`, `32` |

## Hardware

- **NVIDIA GPU (CUDA):** install CUDA for GPU acceleration.
- **Apple Silicon (MPS):** use PyTorch 2.0 or newer.
- **CPU:** works, but training is much slower.

## Using a model you trained

```python
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "models/stoner-psych-lora",
    safety_checker=None,
).to("cuda")  # or "mps" / "cpu"

image = pipe("cosmic stoner rock album cover", num_inference_steps=25).images[0]
image.save("generated_cover.png")
```

## Tests

```bash
python -m pytest tests
```

## Troubleshooting

- **Memory errors:** lower `BATCH_SIZE` in `dataloader.py`.
- **Slow training:** check that GPU acceleration is active (see Hardware).
- **Missing files:** make sure all the data directories from Setup exist.
- **API errors:** check the token in your `.env` file.
- **"Gated repo" or 401 when loading the model:** request access on the model page, then run `huggingface-cli login`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report bugs, send changes, and run the tests.

## License

The code is released under the [MIT License](LICENSE). The album covers in `covers/` belong to their respective rights holders and are not covered by it.

## Security

Never commit tokens. Secret scanning runs on every push and pull request.

Report security problems privately. See [SECURITY.md](SECURITY.md).
