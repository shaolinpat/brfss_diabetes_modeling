# brfss_diabetes/preprocessing.py

import numpy as np
import pandas as pd
import re
from typing import List

from brfss_diabetes.config import AGE_CATEGORY_MIDPOINTS


def recode_missing(df, column, missing_codes):
    """
    Replace any value in missing codes with pd.NA in df[column].

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        column (str): The name of the column to modify.
        missing_codes (iterable): Values to treat as missing, e.g., [7, 8, 9].

    Returns:
        pd.DataFrame: The modified DataFrame with pd.NA in place of missing values.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in DataFrame columns: {list(df.columns)}"
        )

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if not isinstance(missing_codes, (list, set, tuple)):
        raise ValueError(
            f"`missing_codes` must be a list, set, or tuple, got {type(missing_codes)}"
        )

    missing_codes = set(missing_codes)

    df[column] = df[column].replace(missing_codes, pd.NA)

    return df


def recode_binary(df, column, yes_codes=[1], no_codes=[2]):
    """
    Recode values into 'Yes', 'No', or pd.NA.

    Parameters:
        df: DataFrame
        column: str — column to recode
        yes_codes: iterable — values to treat as 'Yes'
        no_codes: iterable — values to treat as 'No'

    Returns:
        DataFrame with recoded column (same name, values: 'Yes', 'No', or pd.NA)
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in DataFrame columns: {list(df.columns)}"
        )

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if not isinstance(yes_codes, (list, set, tuple)):
        raise ValueError(
            f"`yes_codes` must be a list, set, or tuple, got {type(yes_codes)}"
        )

    if not isinstance(no_codes, (list, set, tuple)):
        raise ValueError(
            f"`no_codes` must be a list, set, or tuple, got {type(no_codes)}"
        )

    overlap = set(yes_codes) & set(no_codes)
    if overlap:
        raise ValueError(
            f"`yes_codes` and `no_codes` have overlapping values: {overlap}"
        )

    yes_codes = set(yes_codes)
    no_codes = set(no_codes)

    def map_value(x):
        if pd.isna(x):
            return pd.NA
        elif x in yes_codes:
            return "Yes"
        elif x in no_codes:
            return "No"
        else:
            return pd.NA

    df[column] = df[column].apply(map_value).astype("category")

    return df


def recode_binary_to_int(df, column, yes_values=["Yes"], no_values=["No"]):
    """
    Convert text-based binary values (e.g., "Yes"/"No") into integers (1/0), preserving pd.NA.

    The function automatically lowercases and strips whitespace from both the input column
    and the yes/no comparison values.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame.

    column : str
        The name of the column to recode.

    yes_values : list of str, default=["Yes"]
        Values (case-insensitive) to treat as 1.

    no_values : list of str, default=["No"]
        Values (case-insensitive) to treat as 0.

    Returns
    -------
    pd.DataFrame
        A copy of the DataFrame with the recoded column as integers (nullable Int64).

    Raises
    ------
    ValueError
        If inputs are not valid or overlap.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")

    if not isinstance(yes_values, list) or not all(
        isinstance(v, str) for v in yes_values
    ):
        raise ValueError("`yes_values` must be a list of strings")

    if not isinstance(no_values, list) or not all(
        isinstance(v, str) for v in no_values
    ):
        raise ValueError("`no_values` must be a list of strings")

    # Normalize mapping values
    yes_values = {v.strip().lower() for v in yes_values}
    no_values = {v.strip().lower() for v in no_values}

    if yes_values & no_values:
        raise ValueError(
            f"`yes_values` and `no_values` overlap: {yes_values & no_values}"
        )

    df = df.copy()

    def safe_map(x):
        if pd.isna(x):
            return pd.NA
        val = str(x).strip().lower()
        if val in yes_values:
            return 1
        if val in no_values:
            return 0
        return pd.NA

    df[column] = df[column].map(safe_map).astype("Int64")
    return df


def normalize_numeric(df, column, new_column):
    """
    Convert age category codes to midpoint values.
    Category:
        1 -> 18-24 -> 22
        2 -> 25-29 -> 27
        ...
        13 -> 80+   -> 85

    Parameters:
        df: DataFrame
        column: str — column to recode
        new_name: what to call the column after recoding

    Returns:
        DataFrame with recoded column (new_name, values: 22 or 37 or pd.NaN)
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in DataFrame columns: {list(df.columns)}"
        )

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if not isinstance(new_column, str):
        raise ValueError(f"`new_column` must be a string, got {type(new_column)}")

    df[new_column] = df[column].map(AGE_CATEGORY_MIDPOINTS).astype("Float64")

    return df


def convert_implied_decimal(df, column="_BMI", new_column="BMI"):
    """
    Convert an implied two-place decimal to a decimal (e.g., 3047 -> 30.47)
    Treat any value >= 9000 as missing (pd.NA).

    Parameters:
        df: DataFrame
        column: str — column whose values to convert
        new_name: what to call the column after converting

    Returns:
        DataFrame with recoded column (new_name, value: 33.24, where the old value as 3324)
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in DataFrame columns: {list(df.columns)}"
        )

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if not isinstance(new_column, str):
        raise ValueError(f"`new_column` must be a string, got {type(new_column)}")

    # 1. Convert to numeric first, safely
    df[column] = pd.to_numeric(df[column], errors="coerce")

    # 2. Remove invalid values (e.g., CDC often codes 9999 as missing)
    df.loc[df[column] >= 9000, column] = pd.NA

    # 3. Scale to decimal
    df[new_column] = df[column] / 100.0
    df[new_column] = df[new_column].astype("Float64")

    # 4. Kill off corrupted or impossible float values
    df.loc[(df[new_column] < 1e-5) | (df[new_column] > 99), new_column] = pd.NA

    return df


def recode_bmi_category(df, column="_BMI5CAT", new_column="BMI_CAT"):
    """
    Convert from a numeric category to a string category for easy of use.
    Map _BMI5CAT codes to text labels:
        1 -> "Underweight"
        2 -> "Normal"
        3 -> "Overweight"
        4 -> "Obese"
        Blank or 9999 -> pd.NA

    Parameters:
        df: DataFrame
        column: str — column whose values to convert
        new_column: what to call the column after converting

    Returns:
        DataFrame with recoded column (new_name, value: Normal, where the old value as 2)
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in DataFrame columns: {list(df.columns)}"
        )

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if not isinstance(new_column, str):
        raise ValueError(f"`new_column` must be a string, got {type(new_column)}")

    bmi_mapping = {1: "Underweight", 2: "Normal", 3: "Overweight", 4: "Obese"}

    df[new_column] = df[column].map(bmi_mapping).astype("category")

    return df


def move_column_to_end(df, column):
    """
    Moves the specified column to the end of the DataFrame if it exists.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        column (str): Column name to move.

    Returns:
        pd.DataFrame: DataFrame with the specified column at the end.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if not isinstance(column, str):
        raise ValueError(f"`column` must be a string, got {type(column)}")

    if column not in df.columns:
        return df
    cols = [col for col in df.columns if col != column] + [column]
    return df[cols]


def clean_column_names(df):
    """
    Cleans DataFrame column names by:
    - Converting to lowercase
    - Replacing '/', '<', '>', '+', and spaces with meaningful underscores
    - Removing problematic characters for modeling, plotting, or file handling

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with original column names.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned column names.
    """
    replacements = {
        "<": "less_than",
        ">": "greater_than",
        "+": "plus",
        "/": " ",
        " ": "_",
    }

    def clean(col):
        for old, new in replacements.items():
            col = col.replace(old, new)
        col = col.lower()
        col = re.sub(
            r"(?<=[a-z])(?=\d)", "_", col
        )  # insert _ between letters and numbers
        col = re.sub(r"_+", "_", col)  # collapse multiple underscores
        col = re.sub(r"-", "_", col)  # change - to _
        return col.strip("_")

    df.columns = [clean(col) for col in df.columns]

    return df


def impute_features(
    df: pd.DataFrame, median_impute_cols: List[str], binary_impute_cols: List[str]
) -> pd.DataFrame:
    """
    Imputes missing values in the DataFrame:

    - Median imputation for continuous features.
    - Binary imputation with -1 for missing values, assuming binary features are 0/1.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to impute.
    median_impute_cols : List[str]
        List of columns to median-impute (e.g., continuous variables).
    binary_impute_cols : List[str]
        List of binary columns (0/1) to fill missing values with -1.

    Returns
    -------
    pd.DataFrame
        Imputed DataFrame.

    Raises
    ------
    ValueError
        If inputs are not of expected types or columns are missing from the DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("`df` must be a pandas DataFrame")

    if not isinstance(median_impute_cols, list) or not all(
        isinstance(col, str) for col in median_impute_cols
    ):
        raise ValueError("`median_impute_cols` must be a list of strings")

    if not isinstance(binary_impute_cols, list) or not all(
        isinstance(col, str) for col in binary_impute_cols
    ):
        raise ValueError("`binary_impute_cols` must be a list of strings")

    missing_cols = [
        col for col in median_impute_cols + binary_impute_cols if col not in df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"The following columns were not found in the DataFrame: {missing_cols}"
        )

    for col in median_impute_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in binary_impute_cols:
        df[col] = df[col].fillna(-1)

    return df


def apply_category_maps(df, category_maps, verbose=False):
    """
    Applies label mappings to selected columns in a DataFrame, but only if the
    column exists and its values are numeric types (int/float).

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing coded categorical variables.

    category_maps : dict
        A dictionary mapping column names to dicts of {code: label} pairs.

    verbose : bool, default=False
        If True, print out which columns were successfully mapped.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with mapped labels applied where appropriate.

    list of str
        A list of column names that were successfully mapped.

    Raises
    ------
    ValueError
        If df is not a DataFrame or if category_maps is not a dict.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input df must be a pandas DataFrame.")
    if not isinstance(category_maps, dict):
        raise ValueError("category_maps must be a dictionary.")

    df_copy = df.copy()
    mapped_columns = []

    for col, mapping in category_maps.items():
        if col in df_copy.columns:
            unique_vals = df_copy[col].dropna().unique()
            unique_types = {type(v).__name__ for v in unique_vals}
            if unique_types <= {"int", "float", "int64", "float64", "Int64"}:
                df_copy[col] = df_copy[col].map(mapping)
                mapped_columns.append(col)

    if verbose and mapped_columns:
        print(f"Mapped columns: {mapped_columns}")

    return df_copy, mapped_columns


def prepare_common_features(
    df: pd.DataFrame, common_features: list, categorical_cols=None, verbose=False
) -> pd.DataFrame:
    """
    Prepare BRFSS features for modeling:
    - Validates inputs
    - Filters to required columns
    - Drops rows with missing or invalid binary values for truly common binary columns
    - One-hot encodes categorical variables

    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame (already cleaned and binary recoded)

    common_features : list of str
        List of required columns, including "diabetes"

    categorical_cols : list of str, optional
        Columns to one-hot encode (default is BRFSS-specific known categoricals)

    verbose : bool, optional
        If True, prints debug info

    Returns:
    --------
    pd.DataFrame
        Cleaned and encoded DataFrame ready for modeling
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("`df` must be a pandas DataFrame")

    if not isinstance(common_features, list) or not all(
        isinstance(f, str) for f in common_features
    ):
        raise ValueError("`common_features` must be a list of strings")

    if "diabetes" not in df.columns:
        raise ValueError("Missing required target column: 'diabetes'")

    missing_columns = [col for col in common_features if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns from DataFrame: {missing_columns}")

    required_columns = common_features.copy()
    df_common = df[required_columns].copy()

    if verbose:
        print("Initial shape:", df_common.shape)

    df_common = df_common[df_common["diabetes"].isin([0, 1])]
    if verbose:
        print("After filtering valid diabetes labels (0/1):", df_common.shape)

    true_common_binary = ["smoke_100", "exercise_any", "drink_any"]
    for col in true_common_binary:
        if col in df_common.columns:
            df_common.loc[~df_common[col].isin([0, 1]), col] = pd.NA

    before_drop = len(df_common)
    df_common = df_common.dropna(subset=true_common_binary)
    after_drop = len(df_common)
    if verbose:
        print(
            f"Dropped {before_drop - after_drop} rows due to missing common binary values."
        )

    if "food_insecurity" in df_common.columns:
        if verbose:
            print("Before mapping food_insecurity:")
            print(df_common["food_insecurity"].value_counts(dropna=False).sort_index())

        ordinal_map = {
            5.0: 0,  # Never insecure
            4.0: 1,  # Rarely insecure
            3.0: 2,  # Sometimes insecure
            2.0: 3,  # Usually insecure
            1.0: 4,  # Always insecure
        }
        df_common["food_insecurity"] = (
            df_common["food_insecurity"].astype(float).map(ordinal_map).astype("Int64")
        )

        if verbose:
            print("After mapping food_insecurity:")
            print(df_common["food_insecurity"].value_counts(dropna=False).sort_index())

    if categorical_cols is None:
        categorical_cols = [
            "sex",
            "educa",
            "bmi_cat",
            "smoke_freq",
            "employment",
            "general_health",
            "race_ethnicity",
            "checkup_time",
        ]

    cat_cols_present = [col for col in categorical_cols if col in df_common.columns]
    df_common = pd.get_dummies(df_common, columns=cat_cols_present, drop_first=False)
    df_common = clean_column_names(df_common)

    if verbose:
        print(f"Column names after cleaning: {df_common.columns}")
        print("After one-hot encoding:", df_common.shape)

    df_common = move_column_to_end(df_common, "diabetes")

    return df_common
