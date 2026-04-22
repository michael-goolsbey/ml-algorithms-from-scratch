# Stochastic Gradient Descent (SGD) binary classifier implemented from scratch.

from __future__ import annotations

import math
from pathlib import Path


def read_gd_data(file_path: str | Path) -> list[list[int]]:
    # Reads a whitespace-delimited dataset, skips the header row, and converts
    # each remaining row into integers for training or testing later.
    file_path = Path(file_path)
    data: list[list[int]] = []

    with file_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines[1:]:
        line = line.strip()
        if line:
            instance = [int(value) for value in line.split()]
            data.append(instance)

    return data


def activation_function(h: float) -> float:
    # Converts the raw linear score into a value between 0 and 1 that can be
    # treated like the model's predicted probability for class 1.
    return 1 / (1 + math.exp(-h))


def train(train_data: list[list[int]], learning_rate: float = 0.05) -> list[float]:
    # Sets up one weight for each input feature plus one extra bias weight.
    num_features = len(train_data[0]) - 1
    weights = [0.0] * (num_features + 1)

    # Processes each training example one at a time and updates the weights
    # immediately using the prediction error for that example.
    for instance in train_data:
        x = instance[:-1]
        y = instance[-1]

        # Computes the linear combination of the input features and current
        # weights, including the bias term.
        h = 0.0
        for i in range(num_features):
            h += weights[i] * x[i]
        h += weights[-1]

        # Applies the sigmoid, measures the prediction error, and uses that
        # error to adjust each feature weight.
        z = activation_function(h)
        error = y - z

        for i in range(num_features):
            weights[i] += learning_rate * error * x[i]

        # Updates the bias separately so the model can shift the decision
        # boundary even if all feature values are zero.
        weights[-1] += learning_rate * error

    return weights


def test(test_data: list[list[int]], weights: list[float], threshold: float) -> float:
    # Uses the learned weights to make predictions for each test example and
    # measures how many of those predictions are correct.
    num_features = len(test_data[0]) - 1
    correct = 0
    total = len(test_data)

    for instance in test_data:
        x = instance[:-1]
        y = instance[-1]

        # Recomputes the model score for the current example using the learned
        # weights and bias.
        h = 0.0
        for i in range(num_features):
            h += weights[i] * x[i]
        h += weights[-1]

        # Converts the score to a probability-like value, turns it into a
        # binary class using the threshold, and checks whether it matches.
        z = activation_function(h)
        y_pred = 1 if z >= threshold else 0

        if y_pred == y:
            correct += 1

    return correct / total


def gradient_descent(
    df_train: list[list[int]],
    df_test: list[list[int]],
    learning_rate: float = 0.05,
    threshold: float = 0.5,
) -> tuple[float, float]:
    # Trains the model once on the training data, then evaluates the final
    # weights on both the training and test sets for comparison later.
    weights = train(df_train, learning_rate)
    train_accuracy = test(df_train, weights, threshold)
    test_accuracy = test(df_test, weights, threshold)
    return train_accuracy, test_accuracy
