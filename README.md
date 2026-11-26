# Handwritten Digit Recognition using Artificial Neural Network (ANN)

A deep learning classification project built with TensorFlow/Keras that recognizes handwritten digits (`0–9`) trained and evaluated on the MNIST dataset.

---

## Project Structure

```text
├── HDWDR_Final.ipynb     # Main Jupyter/Colab notebook (training & evaluation on MNIST)
├── README.md             # Project documentation and report
└── requirements.txt      # Required Python packages
```

---

## 1. Summary of Work
- Built and trained a feedforward Artificial Neural Network (ANN) using TensorFlow/Keras to classify handwritten digits (`0–9`) from the MNIST dataset.
- Implemented pixel normalization (`[0, 1]`), random seed locking (`SEED = 42`) for reproducibility, and Dropout regularization (`0.2`) to prevent overfitting.
- Achieved **99.07% training accuracy** and **97.89% test accuracy** across 9 training epochs on the MNIST benchmark.

---

## 2. Introduction
Handwritten digit recognition is a core pattern recognition and computer vision task with real-world applications in automated postal sorting, bank check processing, and form digitization. Variations in stroke width, slant, size, and spacing make traditional rule-based heuristics unreliable. Neural networks overcome this by learning feature representations directly from labeled pixel data. This project implements a multi-layer ANN trained and evaluated on the standard 28×28 grayscale MNIST dataset.

---

## 3. What Has Been Done Before with the Project?
- **Benchmark Context:** The MNIST dataset (60,000 training images and 10,000 test images of size 28×28) serves as a standard benchmark for evaluating image classification models, progressing from linear classifiers and multi-layer perceptrons (MLPs) to Convolutional Neural Networks (CNNs).
- **Project Progression:**
  1. Loaded and explored the MNIST dataset shapes (`(60000, 28, 28)` train, `(10000, 28, 28)` test) and pixel intensity distributions.
  2. Normalized pixel values into `[0, 1]` and configured deterministic execution (`PYTHONHASHSEED`, NumPy, Python `random`, and TensorFlow op determinism).
  3. Designed, compiled, and trained a regularized Sequential ANN and plotted training vs. validation loss and accuracy curves.
  4. Evaluated final model accuracy across both the 60,000 training images and 10,000 unseen MNIST test images.

---

## 4. Proposed Method

### A. Data Preprocessing
- **MNIST Training & Test Data:** Scaled 8-bit grayscale pixel values (`0–255`) by dividing by `255.0` to map inputs into `[0, 1]`.

### B. ANN Architecture (`109,386` Total Trainable Parameters)

| Layer | Type | Output Shape | Activation | Parameters |
| :--- | :--- | :--- | :--- | :--- |
| Input | `Flatten(input_shape=(28, 28))` | `(None, 784)` | — | `0` |
| Hidden Layer 1 | `Dense(128)` | `(None, 128)` | ReLU | `100,480` |
| Regularization 1 | `Dropout(0.2)` | `(None, 128)` | — | `0` |
| Hidden Layer 2 | `Dense(64)` | `(None, 64)` | ReLU | `8,256` |
| Regularization 2 | `Dropout(0.2)` | `(None, 64)` | — | `0` |
| Output Layer | `Dense(10)` | `(None, 10)` | Softmax | `650` |

### C. Training Configuration
- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Cross-Entropy
- **Batch Size:** `32`
- **Epochs:** `9`
- **Validation Split:** Evaluated against the `10,000` MNIST test images after every epoch

---

## 5. Performance Analysis

### Training & Validation Progression

| Epoch | Train Accuracy | Train Loss | Validation Accuracy | Validation Loss |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 90.23% | 0.3250 | 95.54% | 0.1382 |
| 2 | 95.35% | 0.1546 | 97.06% | 0.0958 |
| 3 | 96.37% | 0.1212 | 97.07% | 0.0911 |
| 4 | 96.92% | 0.1009 | 97.41% | 0.0858 |
| 5 | 97.24% | 0.0907 | 97.62% | 0.0754 |
| 6 | 97.49% | 0.0801 | 97.71% | 0.0712 |
| 7 | 97.64% | 0.0759 | 97.77% | 0.0753 |
| 8 | 97.80% | 0.0689 | 97.91% | 0.0736 |
| 9 | 97.93% | 0.0646 | 97.89% | 0.0780 |

### Final Evaluation Metrics
- **Final Training Set Accuracy:** `99.07%` (`0.9907`)
- **Final Test Set Accuracy:** `97.89%` (`0.9789`)
- **Observations:** Both training and validation loss decreased rapidly during the first 6 epochs and stabilized around epochs 7–9. The small `1.18%` gap between training and test accuracy confirms that the `0.2` Dropout layers effectively controlled overfitting on the MNIST dataset.

---

## 6. Conclusion and Future Scope
- **Conclusion:** A lightweight 2-hidden-layer ANN with ReLU activations and Dropout regularization achieves **97.89%** test accuracy on the MNIST dataset using only `109,386` parameters.
- **Future Scope:**
  - Upgrade the architecture to a Convolutional Neural Network (CNN) to capture 2D spatial features and improve shift invariance beyond flattened dense layers.
  - Apply data augmentation (random rotations, shifts, and zoom) during training to improve generalization on external handwritten digit images outside MNIST.
  - Add a confusion matrix and per-class precision/recall breakdown to analyze specific digit misclassifications (e.g., `4` vs. `9`, `3` vs. `5`).

---

## Setup & How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the notebook:**
   Open `HDWDR_Final.ipynb` in Jupyter Notebook, VS Code, or Google Colab and run the cells sequentially to load MNIST, train the ANN, and view evaluation results.