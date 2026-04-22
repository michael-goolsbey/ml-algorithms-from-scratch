# ML Algorithms from Scratch

This project implements two classic machine learning algorithms from scratch in Python for binary classification:

- Stochastic Gradient Descent (SGD)
- ID3 Decision Tree

The code is split into reusable Python modules under `src/`. You can run both implementations either through the notebook in `notebooks/` or through the standalone `run_all.py` script.

## Required Dataset Files

Place these files inside the `data/` folder:

- `gd-train.dat`
- `gd-test.dat`
- `id3-train.dat`
- `id3-test.dat`

## Running the Project

To run everything from the terminal without the notebook:

```bash
python run_all.py
```

To run the notebook version instead:

```bash
jupyter notebook notebooks/sgd_and_id3_from_scratch.ipynb
```

Then run all cells.
