"""A small binary-classification neural network built only with NumPy."""

import numpy as np

from src.activations import relu, relu_derivative, sigmoid


class StudentNeuralNetwork:
    """One hidden-layer network for predicting a Pass (1) or Fail (0)."""

    def __init__(self, input_size=4, hidden_size=6, learning_rate=0.1, seed=42):
        random_generator = np.random.default_rng(seed)
        self.learning_rate = learning_rate

        # Small random weights prevent all neurons from learning the same feature.
        self.weights_input_hidden = random_generator.normal(
            0, np.sqrt(2 / input_size), size=(input_size, hidden_size)
        )
        self.bias_hidden = np.zeros((1, hidden_size))
        self.weights_hidden_output = random_generator.normal(
            0, np.sqrt(2 / hidden_size), size=(hidden_size, 1)
        )
        self.bias_output = np.zeros((1, 1))
        self.loss_history = []

    def forward_propagation(self, features):
        """Calculate hidden and output values using matrix multiplication."""
        self.hidden_linear = np.dot(features, self.weights_input_hidden) + self.bias_hidden
        self.hidden_activation = relu(self.hidden_linear)
        self.output_linear = np.dot(self.hidden_activation, self.weights_hidden_output) + self.bias_output
        self.output_activation = sigmoid(self.output_linear)
        return self.output_activation

    @staticmethod
    def calculate_loss(predictions, targets):
        """Mean squared error loss for the binary output."""
        return np.mean((predictions - targets) ** 2)

    def backpropagation(self, features, targets, predictions):
        """Calculate gradients of every weight and bias with the chain rule."""
        number_of_students = features.shape[0]
        output_error = predictions - targets
        # Derivative of MSE and sigmoid at the output layer.
        output_delta = (2 / number_of_students) * output_error * predictions * (1 - predictions)

        self.gradient_weights_hidden_output = np.dot(self.hidden_activation.T, output_delta)
        self.gradient_bias_output = np.sum(output_delta, axis=0, keepdims=True)

        hidden_error = np.dot(output_delta, self.weights_hidden_output.T)
        hidden_delta = hidden_error * relu_derivative(self.hidden_linear)
        self.gradient_weights_input_hidden = np.dot(features.T, hidden_delta)
        self.gradient_bias_hidden = np.sum(hidden_delta, axis=0, keepdims=True)

    def gradient_descent(self):
        """Update parameters by moving opposite to their gradients."""
        self.weights_input_hidden -= self.learning_rate * self.gradient_weights_input_hidden
        self.bias_hidden -= self.learning_rate * self.gradient_bias_hidden
        self.weights_hidden_output -= self.learning_rate * self.gradient_weights_hidden_output
        self.bias_output -= self.learning_rate * self.gradient_bias_output

    def train(self, features, targets, epochs=2000, print_every=200):
        """Repeat forward propagation, loss calculation, backpropagation and updates."""
        self.loss_history = []
        for epoch in range(epochs):
            predictions = self.forward_propagation(features)
            loss = self.calculate_loss(predictions, targets)
            self.loss_history.append(loss)
            self.backpropagation(features, targets, predictions)
            self.gradient_descent()
            if (epoch + 1) % print_every == 0 or epoch == 0:
                print(f"Epoch {epoch + 1:4d}/{epochs} - Loss: {loss:.5f}")
        return self.loss_history

    def predict_probabilities(self, features):
        """Return pass probabilities after a forward pass."""
        return self.forward_propagation(features)

    def predict(self, features, threshold=0.5):
        """Convert probabilities to class labels using a 0.5 decision threshold."""
        return (self.predict_probabilities(features) >= threshold).astype(int)

