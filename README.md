# pytorch-cifer10.py

A collection of PyTorch image classifiers for CIFAR-10 and MNIST datasets, with TensorBoard integration for training visualization.

[![License](https://img.shields.io/github/license/conao3/pytorch-cifer10.py.svg?style=flat-square)](https://github.com/conao3/pytorch-cifer10.py/blob/master/LICENSE)
[![Release](https://img.shields.io/github/tag/conao3/pytorch-cifer10.py.svg?style=flat-square)](https://github.com/conao3/pytorch-cifer10.py/releases)

## Overview

This repository provides simple, educational implementations of convolutional neural networks (CNNs) for image classification tasks using PyTorch. It includes training scripts for both CIFAR-10 and MNIST datasets, along with experiments using different architectures and loss functions.

## Features

- **CIFAR-10 Classifier** - Custom CNN architecture with TensorBoard logging for loss and accuracy tracking
- **MNIST Classifier** - Lightweight CNN for handwritten digit recognition
- **ResNet18 Baseline** - Pretrained ResNet18 evaluation on CIFAR-10
- **GPU Support** - Automatic CUDA detection and GPU acceleration
- **TensorBoard Integration** - Real-time training metrics visualization

## Requirements

- Python 3.6+
- PyTorch
- torchvision
- TensorBoard

## Installation

```bash
# Install core dependencies
pip install torch torchvision tensorboard

# Optional: Install development tools
pip install rope jedi flake8 autopep8 yapf black

# Optional: Install segmentation models (for extended experiments)
pip install segmentation-models-pytorch
```

## Usage

### Training the CIFAR-10 Classifier

```bash
python pytorch-cifer10.py
```

This trains a CNN on the CIFAR-10 dataset for 6 epochs and logs training metrics to TensorBoard. Training progress is printed every 2000 mini-batches.

### Training the MNIST Classifier

```bash
python pytorch-mnist.py
```

Trains a CNN on the MNIST dataset for 2 epochs. The trained model is saved to `mnist_net.pth`.

### Evaluating with Pretrained ResNet18

```bash
python pytorch-unet-cifer10.py
```

Evaluates a pretrained ResNet18 model on the CIFAR-10 test set.

### Viewing TensorBoard Logs

```bash
tensorboard --logdir=./logs
```

Then open http://localhost:6006 in your browser.

## Project Structure

```
pytorch-cifer10.py/
├── pytorch-cifer10.py      # CIFAR-10 classifier with TensorBoard
├── pytorch-mnist.py        # MNIST classifier
├── pytorch-unet-cifer10.py # ResNet18 evaluation
└── README.md
```

## License

MIT License

Copyright (c) Naoya Yamashita

See [LICENSE](./LICENSE) for details.

## Author

Naoya Yamashita ([@conao3](https://github.com/conao3))
