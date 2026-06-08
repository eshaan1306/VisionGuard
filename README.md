# VisionGuard: Adversarial Attacks & Defenses on Deep Learning Vision Models

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge\&logo=PyTorch\&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge\&logo=python\&logoColor=ffdd54)

## Overview

VisionGuard is a PyTorch-based adversarial machine learning framework that studies how vulnerable computer vision models are to adversarial attacks and how different defense strategies affect the tradeoff between clean accuracy and robustness.

The project implements and evaluates gradient-based attacks (FGSM and PGD), adversarial training, and mixed adversarial training on CIFAR-10 using both a custom CNN and ResNet18.

---

## Key Finding

High classification accuracy does not imply robustness.

A standard ResNet18 achieved **83.83%** clean accuracy on CIFAR-10 but collapsed to **0.02%** accuracy under a PGD attack. Adversarial training increased PGD robustness to **32.30%**, while mixed adversarial training recovered a large portion of the lost clean accuracy. These experiments demonstrate the fundamental **accuracy–robustness tradeoff** in deep learning systems.

---

## Final Results

| Model                 | Clean Accuracy | FGSM (ε=0.03) | PGD (ε=0.03) |
| --------------------- | -------------- | ------------- | ------------ |
| Baseline CNN          | 76.31%         | 6.12%         | 0.36%        |
| Standard ResNet18     | **83.83%**     | 9.78%         | 0.02%        |
| Robust ResNet18       | 65.30%         | **39.22%**    | **32.30%**   |
| Mixed Robust ResNet18 | 74.56%         | 36.00%        | 10.35%       |

---

## Robustness Tradeoff Visualization

<p align="center">
  <img src="assets/robustness_chart.png" alt="Robustness Tradeoff Chart" width="850"/>
</p>

The figure highlights the central result of the project:

* Standard models achieve high clean accuracy but fail under attack.
* Pure adversarial training maximizes robustness at the cost of clean accuracy.
* Mixed adversarial training provides a compromise between the two.

---

## Adversarial Attack Demonstration

The model was evaluated using white-box gradient-based attacks constrained under an L∞ norm with ε = 0.03.

### FGSM (Fast Gradient Sign Method)

A single-step attack that perturbs pixels in the direction of the loss gradient.

### PGD (Projected Gradient Descent)

A stronger iterative attack that repeatedly applies gradient updates while keeping perturbations bounded within the allowed threat model.

<p align="center">
  <img src="assets/attack_samples.png" alt="Adversarial Attack Samples" width="850"/>
</p>

The examples show that images remain visually recognizable to humans while causing severe misclassification by the model.

---

## Defense Strategies

### Pure Adversarial Training

The network is trained entirely on adversarially generated examples.

Result:

* Strongest robustness
* Largest drop in clean accuracy

### Mixed Adversarial Training

Training uses both clean and adversarial examples through a joint loss:

```python
loss = 0.5 * loss_clean + 0.5 * loss_adv
```

Result:

* Higher clean accuracy
* Moderate robustness
* Better overall tradeoff

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* Matplotlib
* Convolutional Neural Networks (CNNs)
* ResNet18
* FGSM Attack
* PGD Attack
* Adversarial Training
* Mixed Adversarial Training

---

## Repository Structure

```text
VisionGuard/
│
├── attacks/
│   ├── fgsm.py
│   └── pgd.py
│
├── models/
│   ├── baseline_cnn.py
│   └── resnet.py
│
├── weights/
│   ├── baseline_cnn_clean.pth
│   ├── resnet18_clean.pth
│   ├── resnet18_adv.pth
│   └── resnet18_mixed_adv.pth
│
├── assets/
│   ├── robustness_chart.png
│   └── attack_samples.png
│
├── train.py
├── train_resnet.py
├── train_adv_resnet.py
├── train_mixed_adv_resnet.py
├── evaluate.py
├── visualize_metrics.py
├── visualize_samples.py
└── README.md
```

---

## Lessons Learned

* Higher accuracy does not imply robustness.
* PGD is significantly stronger than FGSM.
* Deep learning models can be fooled by imperceptible perturbations.
* Adversarial training improves robustness but introduces a clean accuracy penalty.
* Mixed adversarial training provides a practical balance between robustness and standard performance.
