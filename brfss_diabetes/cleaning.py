# brfss_diabetes/cleaning.py

import numpy as np
import pandas as pd
from .preprocessing import (
    recode_missing,
    recode_binary,
    normalize_numeric,
    convert_implied_decimal,
    recode_bmi_category,
)


def clean_common_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean BRFSS data for common fields.

    This applies:
    - Common cleaning rules
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    # Diabetes uses 7/8/9 for missing
    df = recode_missing(df, "DIABETE4", [7, 8, 9])
    df = recode_binary(df, "DIABETE4", yes_codes=[1, 2], no_codes=[3, 4])

    # _AGEG5YR uses 14 for don't know/refused/missing
    print("After normalization:", df["_AGEG5YR"].dropna().unique()[:10])
    df = recode_missing(df, "_AGEG5YR", [14])
    df = normalize_numeric(df, "_AGEG5YR", "age")
    print("After normalization:", df["age"].dropna().unique()[:10])

    # SEXVAR has no missing code
    sex_map = {1: "Male", 2: "Female"}
    df["SEX"] = df["SEXVAR"].map(sex_map).astype("category")

    # EDUCA uses 9 for missing
    df = recode_missing(df, "EDUCA", [9])
    edu_map = {
        1: "No school or kindergarten",  # Never attended or only kindergarten
        2: "Elementary",  # Grades 1–8
        3: "Some high school",  # Grades 9–11
        4: "HS or GED",  # High school graduate or GED
        5: "Some college",  # 1–3 years college or tech school
        6: "College graduate",  # 4+ years college
    }
    df["EDUCA"] = df["EDUCA"].map(edu_map).astype("category")

    # _BMI5 uses 9 for missing
    print("Before BMI conversion:", df["_BMI5"].dropna().unique()[:10])
    df = recode_missing(df, "_BMI5", [9])
    df = convert_implied_decimal(df, column="_BMI5", new_column="bmi")
    print("After BMI conversion:", df["bmi"].dropna().unique()[:10])

    # _BMICAT has no missing code
    df = recode_bmi_category(df, column="_BMI5CAT", new_column="BMICAT")

    # SMOKE100 uses 7/9 for missing
    df = recode_missing(df, "SMOKE100", [7, 9])
    df = recode_binary(df, "SMOKE100", yes_codes=[1], no_codes=[2])

    # EXERANY2  uses 7/9 for missing
    df = recode_missing(df, "EXERANY2", [7, 9])
    df = recode_binary(df, "EXERANY2", yes_codes=[1], no_codes=[2])

    return df


def clean_health_days_column(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """
    Cleans a BRFSS health days column by:
    - Mapping 88.0 ("None") to 0.0
    - Mapping 77.0 ("Don't know") and 99.0 ("Refused") to NaN
    - Creating a <column_name>_missing flag indicating if a row was 77.0 or 99.0

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with BRFSS columns

    column_name : str
        The column to clean (e.g., 'poor_health_days')

    Returns
    -------
    pd.DataFrame
        Modified DataFrame with cleaned column and _missing flag
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if not isinstance(column_name, str):
        raise ValueError("`column_name` must be a string")

    if column_name not in df.columns:
        raise ValueError(f"{column_name} not found in DataFrame")

    missing_flag = f"{column_name}_missing"
    df[missing_flag] = df[column_name].isin([77.0, 99.0]).astype("Int64")

    df[column_name] = df[column_name].replace({77.0: pd.NA, 99.0: pd.NA, 88.0: 0.0})
    df[column_name] = df[column_name].astype("Float64")

    return df


def clean_year_specific(df, year):
    """
    Clean BRFSS data for a specific year.

    This applies:
    - Common cleaning rules across all years
    - Year-specific recodes and engineered fields
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if not isinstance(year, int):
        raise ValueError(f"`year` must be an int, got {type(df)}")

    expected_columns = {
        2023: [
            "SDHFOOD1",
            "SMOKDAY2.3",
            "ADDEPEV3",
            "HAVARTH4",
            "CVDSTRK3",
            "VETERAN3",
        ],
        2022: ["SDHFOOD1", "SMOKDAY2.2"],
        # etc.
    }
    missing = [col for col in expected_columns.get(year, []) if col not in df.columns]
    if missing:
        print(f"Warning: Missing expected columns for {year}: {missing}")

    # Depression diagnosis
    if "ADDEPEV3" in df.columns:
        df = recode_missing(df, "ADDEPEV3", [7, 9])
        df = recode_binary(df, "ADDEPEV3", yes_codes=[1], no_codes=[2])
        df["depression_diagnosed"] = df["ADDEPEV3"]

    # Arthritis
    if "HAVARTH4" in df.columns:
        df = recode_missing(df, "HAVARTH4", [7, 9])
        df = recode_binary(df, "HAVARTH4", yes_codes=[1], no_codes=[2])
        df["arthritis"] = df["HAVARTH4"]

    # Stroke
    if "CVDSTRK3" in df.columns:
        df = recode_missing(df, "CVDSTRK3", [7, 9])
        df = recode_binary(df, "CVDSTRK3", yes_codes=[1], no_codes=[2])
        df["stroke"] = df["CVDSTRK3"]

    # Veteran status
    if "VETERAN3" in df.columns:
        df = recode_missing(df, "VETERAN3", [7, 9])
        df = recode_binary(df, "VETERAN3", yes_codes=[1], no_codes=[2])
        df["veteran"] = df["VETERAN3"]

    # SMOKDAY2 variants (only map if present)
    for suffix in ["", ".1", ".2", ".3"]:
        col = f"SMOKDAY2{suffix}"
        if col in df.columns:
            df = recode_missing(df, col, [7, 9])
            smoke_map = {1: "Every day", 2: "Some days", 3: "Not at all"}
            new_col = "smoke_freq" if suffix == "" else f"smoke_freq_{suffix[-1]}"
            df[new_col] = df[col].map(smoke_map).astype("category")

    # Alcohol
    if year in [2019, 2020, 2021]:
        df = recode_missing(df, "DRNKANY5", [7, 9])
        df = recode_binary(df, "DRNKANY5", yes_codes=[1], no_codes=[2])
        df["drink_any"] = df["DRNKANY5"]
    else:
        df = recode_missing(df, "DRNKANY6", [7, 9])
        df = recode_binary(df, "DRNKANY6", yes_codes=[1], no_codes=[2])
        df["drink_any"] = df["DRNKANY6"]

    # Fruit/vegetable consumption
    if year in [2019, 2021]:
        df = recode_missing(df, "_FRTLT1A", [9])
        fruit_map = {1: ">= 1x per day", 2: "< 1x per day"}
        df["fruit_low"] = df["_FRTLT1A"].map(fruit_map).astype("category")

        df = convert_implied_decimal(df, "_VEGESU1", "veg_servings")

    # SNAP usage
    if year in [2019, 2022, 2023]:
        df = recode_missing(df, "FOODSTMP", [7, 9])
        df = recode_binary(df, "FOODSTMP", yes_codes=[1], no_codes=[2])
        df["snap_used"] = df["FOODSTMP"]

    # Food insecurity (only in 2022–2023)
    if year in [2022, 2023]:
        df = recode_missing(df, "SDHFOOD1", [7, 9])
        food_map = {
            1: "Always",
            2: "Usually",
            3: "Sometimes",
            4: "Rarely",
            5: "Never",
        }
        df["food_insecurity"] = df["SDHFOOD1"].map(food_map).astype("category")

    return df


def clean_brfss(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    Clean BRFSS data for a given year.

    This applies:
    - Common cleaning rules across all years
    - Year-specific recodes and engineered fields
    - Adds a 'year' column
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"`df` must be a pandas DataFrame, got {type(df)}")

    if not isinstance(year, int):
        raise ValueError(f"`year` must be an int, got {type(df)}")

    df = clean_common_fields(df)
    df = clean_year_specific(df, year)
    df["year"] = year
    return df
