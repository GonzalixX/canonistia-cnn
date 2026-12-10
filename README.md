<p align="center">
  <img src="docs/media/banner.svg" alt="Canonist.ia: room-type classifier for real-estate listings" width="100%">
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.4" src="https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.44-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Weights &amp; Biases" src="https://img.shields.io/badge/tracked%20with-W%26B-FFBE00?logo=weightsandbiases&logoColor=black">
  <img alt="Best validation accuracy" src="https://img.shields.io/badge/val%20accuracy-94.87%25-7aa2f7">
</p>

<p align="center">
  <b>Upload a listing photo, get back what it shows: kitchen, bedroom, living room, coast, industrial…</b><br>
  Transfer learning on ImageNet backbones, eight architectures compared, served through a Streamlit app.
</p>

---

Real-estate portals receive thousands of photos a day, and someone has to tag each one as *kitchen*, *bedroom*, *street view* and so on before the listing is usable. **Canonist.ia** automates that: a fine-tuned ResNet classifies a photo into one of **15 scene types** and returns the full probability distribution, so low-confidence photos can be routed to a human.

<p align="center">
  <img src="docs/media/demo-images.png" alt="The five demo photos used in the live presentation, with the 224×224 grayscale tensor the model receives inset in each" width="100%">
  <br><sub>The five photos from <code>test/</code> used in the live demo. The inset shows what the network actually sees: grayscale, 3 channels, 224 × 224.</sub>
</p>

## Highlights

| | |
|---|---|
| 🎯 **94.87 % validation accuracy** | ResNet50 with only `layer4` and a new head trained, across 15 classes |
| 🧪 **8 backbones compared** | ResNet18/34/50, ResNeXt50, DenseNet121, MobileNetV3-L, ShuffleNetV2, ConvNeXt-tiny |
| 🧊 **Partial fine-tuning** | Everything frozen except the last residual stage, which keeps training fast on an 8 GB GPU |
| 📉 **Disciplined training** | Adam, `ReduceLROnPlateau`, early stopping on validation loss, runs logged to Weights & Biases |
| 🖥️ **Ready-to-demo app** | Streamlit UI: pick a model, upload a photo, see the prediction, latency and per-class probabilities |

## How it works

```mermaid
flowchart LR
    A["📷 Listing photo<br/>(any size, colour)"] --> B["Grayscale → 3 channels<br/>Resize 224 × 224"]
    B --> C["ResNet backbone<br/>ImageNet weights<br/><i>frozen</i>"]
    C --> D["layer4<br/>(3 residual blocks)<br/><b>fine-tuned</b>"]
    D --> E["New linear head<br/>15 classes"]
    E --> F["Softmax"]
    F --> G["🖥️ Streamlit<br/>label · probabilities · latency"]

    classDef hot fill:#7aa2f7,stroke:#7aa2f7,color:#0d1117
    class D,E hot
```

The `CNN` wrapper in [`cnn.py`](cnn.py) takes any `torchvision` classifier, freezes it, unfreezes the last *N* top-level blocks and swaps the final layer (`fc` or `classifier`, depending on the family) for a fresh 15-way head. The same class handles training, early stopping, W&B logging, prediction and checkpointing, which made it cheap to try many backbones with identical code.

Images are converted to grayscale and replicated to 3 channels because part of the dataset is monochrome; doing it for every image removes colour as a shortcut the model could learn.

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/architectures-dark.svg">
    <img src="docs/media/architectures-light.svg" alt="Validation accuracy per documented run: ResNet50 94.87%, ResNet34 94.47%, 93.8%, 93.7%, ConvNeXt-tiny 90%" width="88%">
  </picture>
</p>

| Model | Trainable part | Train acc. | Validation acc. |
|---|---|---:|---:|
| **ResNet50** | `layer4` (3 blocks) + head | 98.69 % | **94.87 %** |
| **ResNet34** | `layer4` (3 blocks) + head, resumed with a lower LR | 99.16 % | 94.47 % |
| ResNet34 | same, first run | | 93.8 % |
| ResNet34 | same, LR 1e-5 from the start | | 93.7 % |
| ConvNeXt-tiny | partially unfrozen + head | | 90 % |

The best results came from fine-tuning only the last residual stage of ResNet (`layer4.0`, `layer4.1`, `layer4.2`) plus the head. Train accuracy near 99 % against ~94.5 % on validation shows some overfitting, which is why lowering the learning rate helped more than training longer.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/training-curve-dark.svg">
    <img src="docs/media/training-curve-light.svg" alt="Training and validation accuracy per epoch; validation plateaus around 91-92% from epoch 4 and early stopping fires at epoch 11" width="88%">
  </picture>
  <br><sub>The training run whose log is saved in the notebook (ResNet34 checkpoint, Adam 1e-4). Validation flattens after epoch 4 while train keeps climbing; early stopping ends it at epoch 11.</sub>
</p>

<details>
<summary><b>More figures from the notebook</b>: confusion matrix, class balance, sample predictions</summary>
<br>

<p align="center">
  <img src="docs/media/notebook-confusion-matrix.png" alt="Confusion matrix on the validation set: a strong diagonal across all 15 classes" width="48%">
  <img src="docs/media/notebook-class-distribution.png" alt="Training images per class, between roughly 110 and 310" width="48%">
</p>

<p align="center">
  <img src="docs/media/notebook-predictions.png" alt="Four validation images with true→predicted labels: Highway→Highway, Suburb→Suburb, Bedroom→Living room, Office→Office" width="80%">
  <br><sub>Random validation images, <i>true → predicted</i>. The one miss (bedroom → living room) is the most common confusion: two indoor rooms with sofas, beds and soft light.</sub>
</p>

</details>

### The 15 classes

`Bedroom` · `Coast` · `Forest` · `Highway` · `Industrial` · `Inside city` · `Kitchen` · `Living room` · `Mountain` · `Office` · `Open country` · `Store` · `Street` · `Suburb` · `Tall building`

## Getting started

```bash
# 1. Environment (Python 3.11, PyTorch 2.4 + CUDA 12.1, Streamlit, W&B)
conda env create -f environment.yml
conda activate ML

# 2. Train / explore
jupyter lab 03TransferLearning_def.ipynb

# 3. Serve the classifier
streamlit run app.py          # http://localhost:8501
```

The app expects the trained weights in `models/` (`resnet34_3unfreeze.pt`, `resnet50_3unfreeze_lr1e-4.pt`). It runs on Apple Silicon (MPS), CUDA or CPU, picking whichever is available.

> [!NOTE]
> The trained weights (~180 MB) and the image dataset are **not** in the repository: the weights exceed GitHub's limits and the dataset is not redistributable. Train your own with the notebook on an `ImageFolder`-style dataset (`dataset/training/<class>/…`, `dataset/validation/<class>/…`).

## Project structure

```
.
├── 03TransferLearning_def.ipynb   # data exploration, 8 backbones, training, evaluation
├── cnn.py                         # CNN wrapper: freeze/unfreeze, train loop, early stopping, W&B
├── app.py                         # Streamlit app: model picker, upload, prediction, probabilities
├── environment.yml                # conda environment "ML"
├── test/                          # 5 demo photos used in the class presentation
├── docs/media/                    # README figures
├── dataset/   (not tracked)       # training/ and validation/ ImageFolder trees
├── models/    (not tracked)       # .pt checkpoints
└── wandb/     (not tracked)       # Weights & Biases run logs
```

## Team

Group project for **Machine Learning II**, MSc in Big Data (Universidad Pontificia Comillas).

- Gonzalo Bobillo Rincón
- Adrián Gustavo del Pozo Martín
- Guillaume Guers
- Alberto Sáez-Royuela

Experiments were tracked in the team's [Weights & Biases workspace](https://wandb.ai/guillaume_-universidad-pontificia-comillas).
