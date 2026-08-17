"""Train the manual network and make a Pass/Fail prediction for one new student."""

import numpy as np

from src.neural_network import StudentNeuralNetwork
from src.train import load_and_normalize_data


def main():
    print("Enter the new student's details:")
    study_hours = float(input("Study hours: "))
    attendance = float(input("Attendance percentage (0-100): "))
    previous_marks = float(input("Previous marks (0-100): "))
    assignment_score = float(input("Assignment score (0-100): "))
    new_student = np.array(
        [[study_hours, attendance, previous_marks, assignment_score]], dtype=float
    )
    features, targets, means, standard_deviations = load_and_normalize_data()

    network = StudentNeuralNetwork(learning_rate=0.1)
    network.train(features, targets, epochs=2000, print_every=500)

    normalized_student = (new_student - means) / standard_deviations
    probability = network.predict_probabilities(normalized_student)[0, 0]
    prediction = network.predict(normalized_student)[0, 0]
    result_text = "PASS" if prediction == 1 else "FAIL"

    print("\nNew student:")
    print(
        f"  Study hours: {study_hours}, Attendance: {attendance}%, "
        f"Previous marks: {previous_marks}, Assignment score: {assignment_score}"
    )
    print(f"  Pass probability: {probability:.2%}")
    print(f"  Prediction: {result_text}")


if __name__ == "__main__":
    main()
