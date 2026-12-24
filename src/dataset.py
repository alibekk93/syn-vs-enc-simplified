# src/dataset.py
"""Dataset class for loading, preprocessing, and saving datasets."""

import logging
import pandas as pd
import numpy as np

from src.utils import atomic_path
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder

logger = logging.getLogger(__name__)


def _scale(scaler, df, cols, tr):
    """Fit the scaler on the training rows, apply it to every row."""
    scaler.fit(df.loc[tr, cols])
    return pd.DataFrame(scaler.transform(df[cols]), columns=cols, index=df.index)


# Every step takes (df, cols, tr) where `tr` indexes the training rows: constants
# are estimated from df.loc[tr] only and then applied to the whole column. See
# Dataset.preprocess() for how `tr` is kept identical to the split the models draw.
NUMERIC_STEPS = {
    "impute_median":  lambda df, cols, tr: df[cols].fillna(df.loc[tr, cols].median()),
    "impute_mean":    lambda df, cols, tr: df[cols].fillna(df.loc[tr, cols].mean()),
    "standard_scale": lambda df, cols, tr: _scale(StandardScaler(), df, cols, tr),
    "minmax_scale":   lambda df, cols, tr: _scale(MinMaxScaler(), df, cols, tr),
}

CATEGORICAL_STEPS = {
    "impute_mode":   lambda df, cols, tr: df[cols].fillna(df.loc[tr, cols].mode().iloc[0]),
    "onehot_encode": None,  # handled separately — changes column layout
}

# 0/1 columns are imputed but never scaled: they must stay exactly 0/1 in the
# processed file, because synthesizers recognize a binary column by its values
# (see NFlowWrapper.fit) and would otherwise model it as continuous.
BINARY_STEPS = {
    "impute_mode": CATEGORICAL_STEPS["impute_mode"],
}


class Dataset:
    """
    Handles loading, preprocessing, and saving for a single dataset.

    Usage:
        ds = Dataset("heart_disease", cfg="config/datasets.yaml")
        df = ds.load()        # load raw
        df = ds.preprocess(df)
        ds.save(df)

        # or all at once:
        df = ds.run()
    """

    RAW_DIR       = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")

    def __init__(self, name: str, cfg: str, models_cfg: str = "config/models.yaml"):
        """
        Args:
            name:       Dataset name — used to find config entry and resolve file paths
            cfg:        Path to datasets.yaml
            models_cfg: Path to models.yaml. Read for the train/test split parameters
                        only. preprocess() has to draw the very same split that
                        Model.split()/FHEModel.split()/Synthesizer.load_data() will
                        draw later, so those parameters live in exactly one file and
                        every splitter reads them from there.
        """
        from src.utils import load_config

        all_cfg = load_config(cfg)
        if name not in all_cfg:
            raise KeyError(f"Dataset '{name}' not found in config. Available: {list(all_cfg)}")

        self.name     = name
        self.cfg      = all_cfg[name]
        self.features: list = self.cfg.get("features") or []
        self.target:   str  = self.cfg.get("target")

        split_cfg      = load_config(models_cfg)
        self.test_size = split_cfg.get("test_size", 0.2)
        self.seed      = split_cfg.get("random_seed", 42)
        self.stratify  = split_cfg.get("stratify", False)

        raw_cfg            = self.cfg.get("raw_path")
        self.raw_path      = Path(raw_cfg) if raw_cfg else self.RAW_DIR / f"{self.name}.csv"
        processed_cfg      = self.cfg.get("processed_path")
        self.processed_path = Path(processed_cfg) if processed_cfg else self.PROCESSED_DIR / f"{self.name}.csv"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Load → preprocess → save in one call."""
        df = self.load()
        df = self.preprocess(df)
        self.save(df)
        return df

    def load(self) -> pd.DataFrame:
        """Load raw CSV, keep the declared columns, recode missing-value markers
        ("?" and, per dataset, zeros) as NaN, and drop duplicate rows.

        Every step here is fit-free and row-wise, so it runs on the whole file
        before preprocess() draws the train/test split. Removing duplicates must
        happen before that draw, or copies of one record could land in both train
        and test.
        """
        path = self.raw_path
        logger.info(f"[{self.name}] Loading from {path}")
        df = pd.read_csv(path)

        all_cols = self.features + ([self.target] if self.target else [])
        if all_cols and len(all_cols) == len(df.columns):
            df.columns = all_cols

        # Keep only the declared features and target.
        #
        # Nothing downstream filters on `features`: Model/FHEModel build their
        # design matrix as df.drop(columns=[target]), so *any* surplus column in
        # the raw CSV silently becomes a predictor. gestational_diabetes ships a
        # row-identifier column that is not declared here, is therefore never
        # scaled or imputed, and — because the rows are ordered by class —
        # predicts the target almost perfectly on its own (an ID column alone
        # reached test ROC-AUC 1.00). Dropping undeclared columns at load time
        # makes `features` authoritative.
        #
        # Three more datasets rely on this same filter to exclude a column that
        # would leak: cardiotocography's CLASS (a second label for the same
        # recording), mammographic_mass's BI-RADS (the radiologist's own
        # assessment), and heart_failure's time (follow-up duration, unavailable
        # at prediction time). See the notes on those entries in datasets.yaml.
        #
        # Done before preprocess() so that columns derived later (e.g. one-hot
        # expansions, which are not listed in `features`) are not dropped.
        if all_cols:
            missing = [c for c in all_cols if c not in df.columns]
            if missing:
                raise KeyError(
                    f"[{self.name}] Columns declared in config but absent from {path}: "
                    f"{missing}. Available: {list(df.columns)}"
                )
            extra = [c for c in df.columns if c not in all_cols]
            if extra:
                logger.info(
                    f"[{self.name}] Dropping {len(extra)} undeclared column(s): {extra}"
                )
                df = df[all_cols]

        df = df.replace("?", np.nan)
        df = self._zero_as_missing(df)
        logger.info(f"[{self.name}] Loaded {len(df)} rows, {len(df.columns)} columns")

        if (self.cfg.get("preprocessing") or {}).get("drop_duplicates", True):
            df = self._drop_duplicates(df)
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing steps from config, fitting every constant on the
        training partition only.

        The processed file is written whole and split downstream, so this method
        reproduces the split rather than storing it: train_test_split derives one
        index permutation from (n_samples, test_size, random_state, stratify
        labels) and applies it to whatever arrays it is handed — feature values
        never enter the draw. Model.split(), FHEModel.split() and
        Synthesizer.load_data() call it on this same row count with these same
        target labels and parameters, so `train_idx` below is exactly the set of
        rows they will call train.

        Two things this relies on, both enforced here: the target is binarized
        before the draw, so the stratify labels match what the splitters see; and
        no step reorders or drops rows, only columns. Duplicate rows are removed
        earlier, in load(), so the draw already sees the final row count.
        """
        df   = df.copy()
        prep = self.cfg.get("preprocessing", {})

        # --- Binarize target (must precede the draw: it defines the stratify labels) ---
        df = self._binarize_target(df, prep.get("binarize_target", {}))
        df[self.target] = df[self.target].astype(int)

        # --- Reproduce the downstream train/test split ---
        # Split the target Series and keep its index: the returned labels are the
        # row labels the downstream splitters will hand to their own train sets.
        y = df[self.target]
        y_train, y_test = train_test_split(
            y,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=y if self.stratify else None,
        )
        train_idx, test_idx = y_train.index, y_test.index
        logger.info(
            f"[{self.name}] Fitting preprocessing on {len(train_idx)} train rows "
            f"({len(test_idx)} held out, seed={self.seed}, stratify={self.stratify})"
        )

        # --- Numeric ---
        num_cfg  = prep.get("numeric", {})
        num_cols = [c for c in (num_cfg.get("columns") or []) if c in df.columns]
        if num_cols:
            df[num_cols] = df[num_cols].astype(float)
            for step in (num_cfg.get("steps") or []):
                if step not in NUMERIC_STEPS:
                    raise ValueError(f"Unknown numeric step: '{step}'")
                df[num_cols] = NUMERIC_STEPS[step](df, num_cols, train_idx)
                logger.info(f"[{self.name}] [numeric] {step} → {num_cols}")

        # --- Binary (0/1; imputed, never scaled) ---
        bin_cfg  = prep.get("binary", {})
        bin_cols = [c for c in (bin_cfg.get("columns") or []) if c in df.columns]
        if bin_cols:
            df[bin_cols] = df[bin_cols].astype(float)
            for step in (bin_cfg.get("steps") or []):
                if step not in BINARY_STEPS:
                    raise ValueError(f"Unknown binary step: '{step}'")
                df[bin_cols] = BINARY_STEPS[step](df, bin_cols, train_idx)
                logger.info(f"[{self.name}] [binary] {step} → {bin_cols}")
            not_binary = [c for c in bin_cols if not set(df[c].dropna().unique()) <= {0, 1}]
            if not_binary:
                raise ValueError(
                    f"[{self.name}] Columns listed as binary hold values other than 0/1: {not_binary}"
                )

        # --- Categorical ---
        cat_cfg  = prep.get("categorical", {})
        cat_cols = [c for c in (cat_cfg.get("columns") or []) if c in df.columns]
        if cat_cols:
            for step in (cat_cfg.get("steps") or []):
                if step == "onehot_encode":
                    df = self._onehot(df, cat_cols, train_idx)
                    logger.info(f"[{self.name}] [categorical] onehot_encode → {cat_cols}")
                elif step in CATEGORICAL_STEPS:
                    df[cat_cols] = CATEGORICAL_STEPS[step](df, cat_cols, train_idx)
                    logger.info(f"[{self.name}] [categorical] {step} → {cat_cols}")
                else:
                    raise ValueError(f"Unknown categorical step: '{step}'")

        return df

    def save(self, df: pd.DataFrame) -> None:
        """Save processed DataFrame to the resolved processed_path.

        Written atomically: every concurrently running job rewrites this same
        path during its preprocessing stage, and a reader must never see a
        half-written file.
        """
        with atomic_path(self.processed_path) as tmp:
            df.to_csv(tmp, index=False)
        logger.info(f"[{self.name}] Saved → {self.processed_path}")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _zero_as_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Recode 0 as NaN in the columns where the raw file uses it for a missing
        measurement (e.g. diabetes: a glucose or BMI of 0 is not a reading)."""
        cols = (self.cfg.get("preprocessing") or {}).get("zero_as_missing") or []
        if not cols:
            return df
        absent = [c for c in cols if c not in df.columns]
        if absent:
            raise KeyError(f"[{self.name}] zero_as_missing lists columns not in the data: {absent}")

        vals = df[cols].astype(float)
        zeros = (vals == 0).sum()
        df[cols] = vals.mask(vals == 0)
        logger.info(f"[{self.name}] Zeros recoded as missing: {zeros.to_dict()}")
        return df

    def _drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop every row that exactly repeats an earlier one.

        The target is compared as the models will see it, i.e. after
        binarization, so rows that differ only in raw target level (heart_disease
        num 2 vs 3) count as duplicates. The kept row's raw target is unchanged;
        preprocess() binarizes it as usual.

        Rows with identical features but a different label are not duplicates and
        are kept; their count is logged, since it measures label noise.
        """
        key = df.copy()
        has_target = bool(self.target) and self.target in key.columns
        if has_target:
            bin_cfg = (self.cfg.get("preprocessing") or {}).get("binarize_target", {})
            key[self.target] = self._binarized(key[self.target], bin_cfg)

        repeat = key.duplicated()
        n_before = len(df)
        df = df.loc[~repeat].reset_index(drop=True)
        logger.info(
            f"[{self.name}] Dropped {int(repeat.sum())} duplicate row(s): "
            f"{n_before} → {len(df)} rows"
        )

        feats = [c for c in key.columns if c != self.target]
        if has_target and feats:
            conflicting = int(key.loc[~repeat].duplicated(subset=feats, keep=False).sum())
            if conflicting:
                logger.warning(
                    f"[{self.name}] {conflicting} kept row(s) share identical features "
                    f"with a row of the other class"
                )
        return df

    def _binarized(self, y: pd.Series, cfg: dict) -> pd.Series:
        """Target as 0/1 under binarize_target: 1 if value >= threshold. Returned
        unchanged when binarization is disabled."""
        if not cfg.get("enabled"):
            return y
        threshold = cfg.get("threshold")
        if threshold is None:
            raise ValueError(f"[{self.name}] binarize_target is enabled but threshold is not set")
        return (y >= threshold).astype(int)

    def _binarize_target(self, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
        """Binarize target column: 0 if value < threshold, 1 if value >= threshold."""
        if not cfg.get("enabled"):
            return df
        if not self.target or self.target not in df.columns:
            logger.warning(f"[{self.name}] Binarize target enabled but '{self.target}' not found")
            return df

        df[self.target] = self._binarized(df[self.target], cfg)
        logger.info(f"[{self.name}] Binarized '{self.target}' with threshold={cfg.get('threshold')}")
        return df

    def _onehot(self, df: pd.DataFrame, cols: list, tr) -> pd.DataFrame:
        # Categories are learned from the training rows only; handle_unknown="ignore"
        # encodes a level that appears solely in the test rows as an all-zero block.
        enc     = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        enc.fit(df.loc[tr, cols])
        encoded = enc.transform(df[cols])
        enc_df  = pd.DataFrame(
            encoded, columns=enc.get_feature_names_out(cols), index=df.index
        )
        return pd.concat([df.drop(columns=cols), enc_df], axis=1)