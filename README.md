# Student Pass/Fail Neural Network

## Problem statement and objective

This project predicts whether a college student will **Pass** (`1`) or **Fail** (`0`) from study hours, attendance, previous marks, and assignment score. Its objective is to demonstrate the complete learning process of a neural network implemented manually with NumPy.

## Dataset

`data/students.csv` contains sensible sample student records. The four input features are `study_hours`, `attendance` (percent), `previous_marks`, and `assignment_score`. The `result` column is the target: `0 = Fail`, `1 = Pass`.

Before training, the program calculates each feature's mean and standard deviation with NumPy, then standardizes it using `(value - mean) / standard_deviation`. This prevents large-scale features such as attendance from dominating the calculations.

## Neural-network architecture

The network has four input neurons, one hidden layer with six neurons, and one output neuron.

`4 inputs → 6 ReLU hidden neurons → 1 sigmoid output`

- **Weight and bias initialization:** weights start as small random normal values; biases start at zero.
- **Matrix multiplication:** each layer calculates `X · W + b` with `numpy.dot`.
- **Forward propagation:** input values move through the hidden layer and then output layer to produce a pass probability.
- **ReLU:** `max(0, x)` is used by the hidden layer. Its derivative is 1 for positive values and 0 otherwise.
- **Sigmoid:** `1 / (1 + exp(-x))` turns the final output into a value between 0 and 1.
- **Loss function:** mean squared error measures the difference between predicted probabilities and actual labels.
- **Backpropagation:** the chain rule calculates gradients for both layers' weights and biases.
- **Gradient descent:** every parameter is updated as `parameter - learning_rate × gradient`.

`src/neural_network.py` contains all of these operations explicitly; no ML or neural-network framework is used.

## Training and evaluation

`src/train.py` loads the CSV with Pandas, manually normalizes inputs with NumPy, uses a deterministic 80/20 train/test split, trains for 2,000 epochs, prints loss throughout training, and displays actual versus predicted test labels with accuracy. It also creates `results/loss.png`, a graph of training loss against epoch.

## Prediction

`src/predict.py` trains the same manual model on the dataset, asks you to enter a new student's four values, normalizes them with the same mean and standard deviation, then prints `PASS` or `FAIL` with its probability.

## Installation

The supplied virtual environment should be used; do not create another one. If its interpreter is valid, activate it in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Required libraries: NumPy (calculations), Pandas (CSV handling), and Matplotlib (loss visualization).

## Run

Run these commands from the project root:

```powershell
python -m src.train
python -m src.predict
```

Example training output has decreasing loss, test accuracy, actual/predicted labels, and `results/loss.png`. Example prediction output ends with `Prediction: PASS` for the supplied new student.

## Technologies and restrictions

Python, NumPy, Pandas, and Matplotlib are the only project dependencies. The neural network is built from scratch with NumPy: no TensorFlow, PyTorch, Keras, scikit-learn neural networks, or other pre-built training library is used.
