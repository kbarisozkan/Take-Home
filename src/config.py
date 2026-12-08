"""Shared configuration: seed, paths, column definitions."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OPENML_CACHE = DATA_DIR / "openml_cache"
RAW_CSV = RAW_DIR / "adult_openml_v2.csv"
RAW_META = RAW_DIR / "adult_openml_v2_metadata.json"
SPLITS_JSON = DATA_DIR / "splits.json"

RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# OpenML dataset identity
OPENML_NAME = "adult"
OPENML_VERSION = 2
OPENML_ID = 1590

TARGET_COL = "class"
POSITIVE_LABEL = ">50K"

NUMERIC_COLS = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]
CATEGORICAL_COLS = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]

# Columns excluded from the model feature set (flagged in the Q1a audit):
#   fnlwgt    -> census sampling weight, not an attribute of the individual
#   education -> one-to-one with education-num (redundant encoding)
# Edit this list to change the modelling feature set; every script reads it.
DROP_FEATURES = ["fnlwgt", "education"]

# Split proportions (train / validation / test)
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)

# Cross-validation protocol used inside the training partition
CV_FOLDS = 5

# ---------------------------------------------------------------- Question 3 (regression)
Q3_SKLEARN_CACHE = DATA_DIR / "sklearn_cache"
Q3_RAW_CSV = RAW_DIR / "california_housing.csv"
Q3_RAW_META = RAW_DIR / "california_housing_metadata.json"
Q3_SPLITS_JSON = DATA_DIR / "splits_q3.json"
Q3_CV_FOLDS_JSON = DATA_DIR / "cv_folds_q3_train.json"
Q3_TARGET = "MedHouseVal"              # median house value, unit = 100,000 USD
Q3_TARGET_UNIT = "100k USD"
Q3_TARGET_CAP = 5.00001                # upper cap of the target in the source data
Q3_FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
               "Latitude", "Longitude"]
Q3_STRAT_BINS = 10                     # target quantile bins used only for stratifying the split
