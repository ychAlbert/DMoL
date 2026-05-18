# Depth-Progressive Monotonic Learning without Backpropagation

This is the source code repository for the paper: **Depth-Progressive Monotonic Learning without Backpropagation**.

## Overview

This repository provides a modular, comprehensive benchmark and implementation of **DMoL (Depth-Progressive Monotonic Learning)**, alongside several alternative training methods that operate without standard backpropagation or with modified feedback mechanisms. 

The objective of DMoL is to train neural network models progressively across their depth while decoupling layers to allow isolated optimization, robust training with non-differentiable modules, and better defense against gradient-based attacks (like FGSM).

## Features

- **Standardized Project Structure:** Data loading, model definitions, and training algorithms are all decoupled.
- **Support for multiple training methodologies:** 
  - `dmol`: Depth-Progressive Monotonic Learning
  - `backprop`: Standard Backpropagation
  - `noprop`: No-propagation method
  - `ff`: Forward-Forward algorithm
  - `fa`: Feedback Alignment
  - `hsic`: HSIC Bottleneck
  - `es`: Evolution Strategies
  - `dgl`: Decoupled Greedy Learning
- **Robustness Benchmarks:** Built-in evaluations for Gaussian noise and FGSM adversarial attacks.
- **Flexible Datasets:** Out-of-the-box support for MNIST, CIFAR-10, CIFAR-100, Tiny-ImageNet, and ImageNet.

## Usage

You can start training by running `main.py` with the appropriate arguments.

```bash
python main.py --method dmol --dataset cifar10 --epochs 90 --batch_size 128
```

For robust evaluation:

```bash
python main.py --method dmol --dataset cifar10 --run_robustness_test
```

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@article{dmol_author_202X,
  title={Depth-Progressive Monotonic Learning without Backpropagation},
  author={Your Name and Co-authors},
  journal={TBD},
  year={202X}
}
```
