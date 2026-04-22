from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.sgd_classifier import gradient_descent, read_gd_data
from src.id3_tree import accuracy, id3, read_id3_data, tree_depth


REQUIRED_DEFAULT_FILES = {
    "gd_train": "gd-train.dat",
    "gd_test": "gd-test.dat",
    "id3_train": "id3-train.dat",
    "id3_test": "id3-test.dat",
}


def validate_file(path: Path, label: str) -> None:
    # Checks that the expected dataset path exists and really points to a file
    # before the program tries to read from it later.
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Expected a file for {label}, but found: {path}")


def run_sgd(gd_train_path: Path, gd_test_path: Path, learning_rate: float, threshold: float) -> tuple[float, float]:
    # Loads the SGD training and test datasets, then runs the full SGD pipeline
    # and returns the resulting training and test accuracy values.
    train_data = read_gd_data(gd_train_path)
    test_data = read_gd_data(gd_test_path)
    return gradient_descent(train_data, test_data, learning_rate=learning_rate, threshold=threshold)



def run_id3(id3_train_path: Path, id3_test_path: Path) -> tuple[float, float, int]:
    # Loads the ID3 training and test datasets, checks that they use the same
    # attribute header, then trains and evaluates the decision tree.
    attributes, train_data = read_id3_data(id3_train_path)
    test_attributes, test_data = read_id3_data(id3_test_path)

    if attributes != test_attributes:
        raise ValueError("ID3 training and test headers do not match.")

    # Builds the decision tree and computes the training accuracy, test
    # accuracy, and final tree depth for reporting.
    tree = id3(train_data, attributes)
    train_accuracy = accuracy(tree, attributes, train_data)
    test_accuracy = accuracy(tree, attributes, test_data)
    depth = tree_depth(tree)
    return train_accuracy, test_accuracy, depth



def build_parser() -> argparse.ArgumentParser:
    # Sets the project root and default data directory so the script can find
    # the expected input files when run from the repository.
    project_root = Path(__file__).resolve().parent
    default_data_dir = project_root / "data"

    # Builds the command-line interface so the user can override data paths
    # and experiment settings without editing the script itself.
    parser = argparse.ArgumentParser(
        description="Run the SGD and ID3 implementations from scratch without using the notebook."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="Directory containing the required .dat files.",
    )
    parser.add_argument(
        "--gd-train",
        type=Path,
        default=None,
        help="Optional explicit path to gd-train.dat",
    )
    parser.add_argument(
        "--gd-test",
        type=Path,
        default=None,
        help="Optional explicit path to gd-test.dat",
    )
    parser.add_argument(
        "--id3-train",
        type=Path,
        default=None,
        help="Optional explicit path to id3-train.dat",
    )
    parser.add_argument(
        "--id3-test",
        type=Path,
        default=None,
        help="Optional explicit path to id3-test.dat",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
        help="Learning rate for SGD.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for SGD.",
    )
    return parser



def resolve_dataset_paths(args: argparse.Namespace) -> dict[str, Path]:
    # Resolves the final dataset paths by choosing either the user-provided
    # file paths or the default filenames inside the data directory.
    data_dir = args.data_dir.resolve()
    dataset_paths = {
        "gd_train": (args.gd_train.resolve() if args.gd_train else data_dir / REQUIRED_DEFAULT_FILES["gd_train"]),
        "gd_test": (args.gd_test.resolve() if args.gd_test else data_dir / REQUIRED_DEFAULT_FILES["gd_test"]),
        "id3_train": (args.id3_train.resolve() if args.id3_train else data_dir / REQUIRED_DEFAULT_FILES["id3_train"]),
        "id3_test": (args.id3_test.resolve() if args.id3_test else data_dir / REQUIRED_DEFAULT_FILES["id3_test"]),
    }

    # Validates each resolved file path before the training and evaluation
    # pipeline starts.
    for label, path in dataset_paths.items():
        validate_file(path, label)

    return dataset_paths



def main() -> int:
    # Parses command-line arguments and then runs both algorithms inside a
    # try/except block so file or data errors can be reported cleanly.
    parser = build_parser()
    args = parser.parse_args()

    try:
        dataset_paths = resolve_dataset_paths(args)

        sgd_train_acc, sgd_test_acc = run_sgd(
            dataset_paths["gd_train"],
            dataset_paths["gd_test"],
            learning_rate=args.learning_rate,
            threshold=args.threshold,
        )

        id3_train_acc, id3_test_acc, id3_depth = run_id3(
            dataset_paths["id3_train"],
            dataset_paths["id3_test"],
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Prints a simple summary of the final results for both algorithms.
    print("ML Algorithms from Scratch")
    print("=" * 26)
    print()

    print("SGD Results")
    print(f"  Training accuracy: {sgd_train_acc * 100:.2f}%")
    print(f"  Test accuracy:     {sgd_test_acc * 100:.2f}%")
    print()

    print("ID3 Results")
    print(f"  Training accuracy: {id3_train_acc:.2f}%")
    print(f"  Test accuracy:     {id3_test_acc:.2f}%")
    print(f"  Tree depth:        {id3_depth}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
