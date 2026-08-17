"""Load student data, train the NumPy network, evaluate it and plot the loss."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.neural_network import StudentNeuralNetwork

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "students.csv"
LOSS_PATH = PROJECT_ROOT / "results" / "loss.png"
FEATURE_COLUMNS = ["study_hours", "attendance", "previous_marks", "assignment_score"]


def load_and_normalize_data():
    """Load CSV data and standardize each feature with manual NumPy calculations."""
    student_data = pd.read_csv(DATA_PATH)
    features = student_data[FEATURE_COLUMNS].to_numpy(dtype=float)
    targets = student_data[["result"]].to_numpy(dtype=float)
    means = np.mean(features, axis=0)
    standard_deviations = np.std(features, axis=0)
    normalized_features = (features - means) / standard_deviations
    return normalized_features, targets, means, standard_deviations


def main():
    features, targets, means, standard_deviations = load_and_normalize_data()
    # Deterministic manual shuffle and 80/20 split; no ML library is used.
    random_generator = np.random.default_rng(42)
    shuffled_indices = random_generator.permutation(len(features))
    split_index = int(0.8 * len(features))
    train_indices = shuffled_indices[:split_index]
    test_indices = shuffled_indices[split_index:]
    train_features, test_features = features[train_indices], features[test_indices]
    train_targets, test_targets = targets[train_indices], targets[test_indices]

    network = StudentNeuralNetwork(learning_rate=0.1)
    losses = network.train(train_features, train_targets)

    predicted_labels = network.predict(test_features)
    accuracy = np.mean(predicted_labels == test_targets) * 100
    print(f"\nTest accuracy: {accuracy:.2f}%")
    print("Actual vs Predicted")
    for actual, predicted in zip(test_targets.flatten(), predicted_labels.flatten()):
        print(f"  Actual: {int(actual)} | Predicted: {int(predicted)}")

    LOSS_PATH.parent.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(losses, color="navy", label="Training loss")
    plt.title("Neural Network Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_PATH, dpi=150)
    plt.close()
    print(f"Loss graph saved to: {LOSS_PATH}")
    return network, means, standard_deviations


if __name__ == "__main__":
    main()
