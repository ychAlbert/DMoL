# Depth-Progressive Monotonic Learning without Global Backpropagation

Official implementation of our **ICML 2026** paper:

**Depth-Progressive Monotonic Learning without Global Backpropagation**
*Chenhao Ye, Rongguang Ye, Yuchao Zhang, and Ming Tang*
**Forty-third International Conference on Machine Learning (ICML 2026)**

## Overview

This repository provides the official implementation of **DMoL (Depth-Progressive Monotonic Learning)**, together with a comprehensive benchmark against several alternative learning methods that avoid global backpropagation or employ modified feedback mechanisms.

DMoL trains neural networks progressively across depth by assigning layer-wise local belief objectives and incrementally refining them as the network grows deeper. By decoupling parameter updates across layers, DMoL alleviates the update-locking constraint imposed by global backpropagation and enables flexible, modular training.

This formulation allows DMoL to support dynamically changing network depth during training while maintaining stable optimization, making it particularly suitable for scenarios with varying computational or device constraints. The framework also naturally accommodates modules for which conventional end-to-end global gradient propagation may be undesirable or unavailable.

## Features

* **Depth-Progressive Monotonic Learning:** Progressive optimization across network depth using layer-wise local belief objectives.
* **Decoupled Layer Updates:** Reduces the inter-layer update dependencies induced by global backpropagation.
* **Dynamic Network Depth:** Supports modifying network depth during training to adapt to available computational and device resources.
* **Standardized Project Structure:** Data loading, model definitions, training algorithms, and evaluation pipelines are modularized and decoupled.
* **Multiple Training Methodologies:**

  * `dmol`: Depth-Progressive Monotonic Learning
  * `backprop`: Standard Backpropagation
  * `noprop`: No-Propagation
  * `ff`: Forward-Forward
  * `fa`: Feedback Alignment
  * `hsic`: HSIC Bottleneck
  * `es`: Evolution Strategies
  * `dgl`: Decoupled Greedy Learning
* **Robustness Benchmarks:** Built-in evaluation under Gaussian noise and FGSM adversarial attacks.
* **Flexible Dataset Support:** Out-of-the-box support for MNIST, CIFAR-10, CIFAR-100, Tiny-ImageNet, and ImageNet.

## Usage

Start training by running `main.py` with the desired method and dataset:

```bash
python main.py --method dmol --dataset cifar10 --epochs 90 --batch_size 128
```

For robustness evaluation:

```bash
python main.py --method dmol --dataset cifar10 --run_robustness_test
```

## Citation

If you find this work useful in your research, please cite our ICML 2026 paper:

```bibtex
@inproceedings{ye2026depthprogressive,
  title     = {Depth-Progressive Monotonic Learning without Global Backpropagation},
  author    = {Chenhao Ye and Rongguang Ye and Yuchao Zhang and Ming Tang},
  booktitle = {Forty-third International Conference on Machine Learning},
  year      = {2026},
  url       = {https://openreview.net/forum?id=q3nEaVeIYZ}
}
```

