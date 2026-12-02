import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join("experiments", "results")
CSV_PATH = os.path.join(RESULTS_DIR, "robustness.csv")