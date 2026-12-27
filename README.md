<p align="center"><img src="docs/assets/banner.png" alt="pytorch-cifer10.py: Simple PyTorch image classifiers for CIFAR-10 and MNIST with TensorBoard" width="880"></p>
<p align="center"><strong>Simple PyTorch image classifiers for CIFAR-10 and MNIST with TensorBoard</strong></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/github/license/conao3/pytorch-cifer10.py" alt="License"></a> <a href="https://github.com/conao3/pytorch-cifer10.py/stargazers"><img src="https://img.shields.io/github/stars/conao3/pytorch-cifer10.py?style=flat" alt="GitHub stars"></a></p>
<p align="center"><a href="#installation">Installation</a> | <a href="#usage">Usage</a> | <a href="#scripts">Scripts</a> | <a href="#license">License</a></p>

Learning PyTorch training loops and TensorBoard metric logging is easier with minimal, self-contained scripts rather than large training frameworks. `pytorch-cifer10.py` collects three compact educational image classification scripts covering CIFAR-10 and MNIST. Each script logs training metrics to `./logs` so you can inspect loss curves and model graphs in TensorBoard right away.

## Installation

Clone the repository and install PyTorch, torchvision, and TensorBoard:

```bash
git clone https://github.com/conao3/pytorch-cifer10.py.git
cd pytorch-cifer10.py
pip install torch torchvision tensorboard
```

## Usage

Run any of the training or evaluation scripts from the repository root:

```bash
python pytorch-cifer10.py
python pytorch-mnist.py
python pytorch-unet-cifer10.py
```

Launch TensorBoard to inspect logged scalar metrics and graphs:

```bash
tensorboard --logdir=./logs
```

Open `http://localhost:6006` in your browser to view the training curves.

## Scripts

| Script | Dataset | Details |
| --- | --- | --- |
| `pytorch-cifer10.py` | CIFAR-10 | Trains a custom CNN for 6 epochs and logs metrics to `./logs`. |
| `pytorch-mnist.py` | MNIST | Trains a classifier for 2 epochs and saves weights to `mnist_net.pth`. |
| `pytorch-unet-cifer10.py` | CIFAR-10 | Evaluates a ResNet18 model on CIFAR-10 with TensorBoard logging. |

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright (c) conao3.
