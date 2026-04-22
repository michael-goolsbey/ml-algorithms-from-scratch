# ID3 decision tree implementation from scratch for binary classification.

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path


def read_id3_data(file_path: str | Path) -> tuple[list[str], list[list[int]]]:
    # Reads a whitespace-delimited ID3 dataset, separates the header from the
    # remaining rows, and converts each data row into integers.
    file_path = Path(file_path)
    data: list[list[int]] = []

    with file_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    header = lines[0].strip().split()
    for line in lines[1:]:
        if line.strip():
            instance = [int(x) for x in line.strip().split()]
            data.append(instance)

    return header[:-1], data


def entropy(examples: list[list[int]]) -> float:
    # Pulls out the class labels from the examples so the function can measure
    # how mixed or pure the current dataset is.
    labels = [row[-1] for row in examples]
    total = len(labels)

    # Returns zero entropy if there are no examples to evaluate.
    if total == 0:
        return 0.0

    # Counts how often each label appears and uses the counts to calculate
    # the entropy value for the dataset.
    counts = Counter(labels)
    ent = 0.0

    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p) if p > 0 else 0.0

    return ent


def information_gain(
    examples: list[list[int]],
    attr_index: int,
    base_entropy: float | None = None,
) -> float:
    # Uses the current dataset entropy, or reuses one passed in earlier, as the
    # starting point for measuring how useful a split on this attribute would be.
    if base_entropy is None:
        base_entropy = entropy(examples)

    total = len(examples)
    if total == 0:
        return 0.0

    # Splits the examples by each value of the chosen attribute and combines
    # their weighted entropies to measure the uncertainty left after the split.
    values = set(row[attr_index] for row in examples)
    remainder = 0.0

    for value in values:
        subset = [row for row in examples if row[attr_index] == value]
        weight = len(subset) / total
        remainder += weight * entropy(subset)

    # Returns how much uncertainty was removed by splitting on this attribute.
    return base_entropy - remainder


def majority_class(examples: list[list[int]]) -> int:
    # Returns a default class when no examples are available.
    if not examples:
        return 0

    # Finds the most common label in the current examples so it can be used
    # when the tree cannot split any further.
    labels = [row[-1] for row in examples]
    return Counter(labels).most_common(1)[0][0]


def id3(examples: list[list[int]], attributes: list[str]):
    # Extracts the current labels and checks the stopping conditions for the
    # recursive tree-building process.
    labels = [row[-1] for row in examples]
    unique_labels = set(labels)

    if len(examples) == 0:
        return 0
    if len(unique_labels) == 1:
        return labels[0]
    if len(attributes) == 0:
        return majority_class(examples)

    # Searches through the remaining attributes to find the one with the
    # highest information gain for the next split.
    best_gain = -1.0
    best_attr = None
    best_index = None
    base_ent = entropy(examples)

    for attr in attributes:
        idx = attributes.index(attr)
        gain = information_gain(examples, idx, base_ent)
        if gain > best_gain:
            best_gain = gain
            best_attr = attr
            best_index = idx

    # Stops splitting and returns the majority class if no attribute improves
    # the dataset enough to justify another branch.
    if best_gain <= 0:
        return majority_class(examples)

    # Creates a new tree node for the best attribute and prepares the list of
    # remaining attributes for the recursive calls.
    tree = {best_attr: {}}
    values = set(row[best_index] for row in examples)
    remaining_attributes = [a for a in attributes if a != best_attr]

    # Builds one subtree for each value of the chosen attribute using a reduced
    # copy of the examples with that attribute removed.
    for value in values:
        subset = [
            row[:best_index] + row[best_index + 1:]
            for row in examples
            if row[best_index] == value
        ]
        subtree = id3(subset, remaining_attributes)
        tree[best_attr][value] = subtree

    return tree


def predict(tree, attributes: list[str], instance: list[int]) -> int:
    # Returns the class directly when the recursion reaches a leaf node.
    if not isinstance(tree, dict):
        return tree

    # Looks up which attribute this node tests and gets the matching value
    # from the current input instance.
    attr = list(tree.keys())[0]
    idx = attributes.index(attr)
    value = instance[idx]

    # Follows the matching branch and removes the used attribute from the
    # instance and attribute list before continuing recursively.
    if value in tree[attr]:
        subtree = tree[attr][value]
        remaining_attrs = [a for a in attributes if a != attr]
        reduced_instance = instance[:idx] + instance[idx + 1:]
        return predict(subtree, remaining_attrs, reduced_instance)

    # Falls back to class 0 if the tree has no branch for this value.
    return 0


def accuracy(tree, attributes: list[str], data: list[list[int]]) -> float:
    # Runs the tree on each example, compares the prediction to the true label,
    # and counts how many classifications were correct.
    correct = 0

    for instance in data:
        y_true = instance[-1]
        y_pred = predict(tree, attributes, instance[:-1])
        if y_pred == y_true:
            correct += 1

    return correct / len(data) * 100


def tree_depth(tree) -> int:
    # Returns zero for a leaf and otherwise measures the deepest branch length
    # so the final tree size can be reported later.
    if not isinstance(tree, dict):
        return 0
    attr = next(iter(tree))
    return 1 + max(tree_depth(subtree) for subtree in tree[attr].values())
