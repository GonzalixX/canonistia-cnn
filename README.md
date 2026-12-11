<p align="center">
  <img src="docs/media/banner.svg" alt="Canonist.ia" width="100%">
</p>

Canonist.ia is a group project from the Machine Learning II course of the MSc in Big Data (Universidad Pontificia Comillas, ICAI). The idea: a real-estate site gets lots of photos for each listing, and someone has to label them as kitchen, bedroom, street and so on. We trained an image classifier for that with transfer learning in PyTorch, and made a small Streamlit app where you upload a photo and get the predicted class with the probability of each of the 15 classes.

<p align="center">
  <img src="docs/media/demo-images.png" alt="The five demo photos, each with the 224×224 grayscale image the model receives" width="100%">
  <br><sub>The five photos in <code>test/</code> that we used for the live demo in class. The small square is what the network actually gets: grayscale, 224 × 224.</sub>
</p>

The classes are: Bedroom, Coast, Forest, Highway, Industrial, Inside city, Kitchen, Living room, Mountain, Office, Open country, Store, Street, Suburb and Tall building.

## How it works

[`cnn.py`](cnn.py) has a `CNN` class that wraps any `torchvision` classifier: it loads the ImageNet weights, freezes everything, unfreezes the last N blocks and replaces the last layer (`fc` or `classifier`, depending on the model) with a new one for 15 classes. The same class handles training with early stopping, logging to Weights & Biases, prediction and saving, so trying another architecture is a one-line change in the notebook.

Images are converted to grayscale with 3 channels and resized to 224 × 224, because part of the dataset is black and white.

Training used Adam (lr 1e-4), `ReduceLROnPlateau` and early stopping on the validation loss.

## Results

We tried ResNet18/34/50, ResNeXt50, DenseNet121, MobileNetV3-Large, ShuffleNetV2 and ConvNeXt-tiny. These are the runs whose validation accuracy we wrote down:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/architectures-dark.svg">
    <img src="docs/media/architectures-light.svg" alt="Validation accuracy: ResNet50 94.87%, ResNet34 94.47%, 93.8%, 93.7%, ConvNeXt-tiny 90%" width="88%">
  </picture>
</p>

| Model | Trained layers | Train acc. | Val acc. |
|---|---|---:|---:|
| ResNet50 | `layer4` (3 blocks) + head | 98.69 % | 94.87 % |
| ResNet34 | `layer4` (3 blocks) + head, continued with a lower LR | 99.16 % | 94.47 % |
| ResNet34 | same, first run | | 93.8 % |
| ResNet34 | same, LR 1e-5 from the start | | 93.7 % |
| ConvNeXt-tiny | last blocks + head | | 90 % |

The best option was to train only the last residual stage of ResNet (`layer4.0`, `layer4.1`, `layer4.2`) and the new head. With ~99 % on train and ~94.5 % on validation there is some overfitting, and lowering the learning rate helped more than training for longer.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/training-curve-dark.svg">
    <img src="docs/media/training-curve-light.svg" alt="Train and validation accuracy per epoch; validation levels off around 91-92% from epoch 4 and early stopping ends the run at epoch 11" width="88%">
  </picture>
  <br><sub>The training run whose output is saved in the notebook (ResNet34, Adam 1e-4). Validation stops improving after epoch 4 and early stopping ends it at epoch 11.</sub>
</p>

<details>
<summary>More figures from the notebook</summary>
<br>

<p align="center">
  <img src="docs/media/notebook-confusion-matrix.png" alt="Confusion matrix on the validation set" width="48%">
  <img src="docs/media/notebook-class-distribution.png" alt="Training images per class" width="48%">
</p>

<p align="center">
  <img src="docs/media/notebook-predictions.png" alt="Four validation images with true and predicted labels" width="80%">
  <br><sub>Random validation images (true → predicted). The miss, bedroom → living room, is the confusion we saw most.</sub>
</p>

</details>

## Running it

```bash
conda env create -f environment.yml     # Python 3.11, PyTorch 2.4 (CUDA 12.1), Streamlit, W&B
conda activate ML
jupyter lab 03TransferLearning_def.ipynb
streamlit run app.py                    # http://localhost:8501
```

The app expects the trained weights in `models/` (`resnet34_3unfreeze.pt` and `resnet50_3unfreeze_lr1e-4.pt`) and uses MPS, CUDA or the CPU, whichever is available.

The weights (~180 MB) and the dataset are not in the repo: the weights are too big for GitHub and we can't share the dataset. To train your own, the notebook expects an `ImageFolder` layout (`dataset/training/<class>/…`, `dataset/validation/<class>/…`).

## Files

```
03TransferLearning_def.ipynb   data exploration, the architectures we tried, training and evaluation
cnn.py                         the CNN wrapper
app.py                         Streamlit app
environment.yml                conda environment "ML"
test/                          the 5 demo photos
dataset/, models/, wandb/      not in git
```

## Team

Gonzalo Bobillo Rincón, Adrián Gustavo del Pozo Martín, Guillaume Guers and Alberto Sáez-Royuela. We tracked the experiments in [Weights & Biases](https://wandb.ai/guillaume_-universidad-pontificia-comillas).
