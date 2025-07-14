# tests/test_preprocessing.py

import pandas as pd
import pandas.testing as pdt
import pytest
import re
from typing import List

import brfss_diabetes
from brfss_diabetes import preprocessing as pp

print(brfss_diabetes.__file__)


# ------------------------------------------------------------------------------
# testing def recode_missing(df, column, missing_codes)
# ------------------------------------------------------------------------------


def test_recode_missing():
    df = pd.DataFrame({"col": [1, 7, 8, 9, 2]})
    df = pp.recode_missing(df, "col", [7, 8, 9])
    assert df["col"].isna().sum() == 3
    assert df["col"].iloc[0] == 1
    assert df["col"].iloc[4] == 2


def test_recode_missing_raises_on_not_dataframe():
    # new_name only needed for recode_missing
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.recode_missing("not_a_df", column="age_code", missing_codes=[7])


def test_recode_missing_raises_on_column_missing():
    df = pd.DataFrame({"some_other_col": [1, 2, 3]})
    with pytest.raises(KeyError, match="not found in DataFrame"):
        pp.recode_missing(df, column="age_code", missing_codes=[7])


def test_recode_missing_raises_on_column_wrong_type():
    df = pd.DataFrame({4: [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`column` must be a string, got <class 'int'>"
    ):
        pp.recode_missing(df, column=4, missing_codes=[7])


def test_recode_missing_replaces_codes():
    df = pd.DataFrame({"col": [1, 7, 9, 2]})
    result = pp.recode_missing(df, "col", [7, 9])
    expected = pd.Series([1, pd.NA, pd.NA, 2], name="col", dtype="object")
    pdt.assert_series_equal(result["col"], expected, check_dtype=False)


def test_recode_missing_invalid_missing_codes_type():
    df = pd.DataFrame({"col": [1, 7, 9]})
    with pytest.raises(
        ValueError, match="`missing_codes` must be a list, set, or tuple"
    ):
        pp.recode_missing(df, "col", 7)  # not a list or set


def test_recode_missing_with_unmatched_code():
    df = pd.DataFrame({"col": [1, 2, 3]})
    result = pp.recode_missing(df, "col", [7, 9])  # 7/9 not in col
    expected = pd.Series([1, 2, 3], name="col")
    pdt.assert_series_equal(result["col"], expected)


# ------------------------------------------------------------------------------
# testing def recode_binary(df, column, yes_codes=[1], no_codes=[2])
# ------------------------------------------------------------------------------


def test_recode_binary():
    df = pd.DataFrame({"col": [1, 2, 3, None]})
    df = pp.recode_binary(df, "col", yes_codes=[1], no_codes=[2])
    expected = pd.Series(["Yes", "No", pd.NA, pd.NA], name="col", dtype="category")
    pdt.assert_series_equal(df["col"], expected, check_dtype=False)


def test_recode_binary_raises_on_not_dataframe():
    # new_name only needed for recode_binary
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.recode_binary("not_a_df", column="age_code", yes_codes=[1], no_codes=[2])


def test_recode_binary_raises_on_column_wrong_type():
    df = pd.DataFrame({4: [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`column` must be a string, got <class 'int'>"
    ):
        pp.recode_binary(df, column=4, yes_codes=[1], no_codes=[2])


def test_recode_binary_raises_on_column_missing():
    df = pd.DataFrame({"some_other_col": [1, 2, 3]})
    with pytest.raises(KeyError, match="not found in DataFrame"):
        pp.recode_binary(df, column="age_code", yes_codes=[1], no_codes=[2])


def test_recode_binary_replaces_codes():
    df = pd.DataFrame({"col": [1, 2, 3, 4]})
    result = pp.recode_binary(df, "col", [1, 2], [3, 4])
    expected = pd.Series(
        pd.Categorical(["Yes", "Yes", "No", "No"], categories=["No", "Yes"]),
        name="col",
    )
    pdt.assert_series_equal(result["col"], expected, check_dtype=False)


def test_recode_binary_with_unmatched_code():
    df = pd.DataFrame({"col": [1, 2, 3, 4, 5]})
    result = pp.recode_binary(df, "col", [1, 2], [3, 4])
    expected = pd.Series(
        pd.Categorical(["Yes", "Yes", "No", "No", pd.NA], categories=["No", "Yes"]),
        name="col",
    )
    pdt.assert_series_equal(result["col"], expected)


def test_recode_binary_raises_on_overlapping_codes():
    df = pd.DataFrame({"col": [1, 2]})
    with pytest.raises(ValueError, match="overlapping"):
        pp.recode_binary(df, "col", yes_codes=[1, 2], no_codes=[2, 3])


def test_recode_binary_invalid_yes_code_type():
    df = pd.DataFrame({"col": [1, 2]})
    with pytest.raises(ValueError):
        pp.recode_binary(df, "col", yes_codes=1, no_codes=[2])  # yes_codes not iterable


def test_recode_binary_invalid_no_code_type():
    df = pd.DataFrame({"col": [1, 2]})
    with pytest.raises(ValueError):
        pp.recode_binary(df, "col", yes_codes=[1], no_codes=2)  # no_codes not iterable


# ------------------------------------------------------------------------------
# testing def recode_binary_to_int(df, column, yes_codes=[1], no_codes=[2])
# ------------------------------------------------------------------------------


def test_recode_binary_to_int_valid():
    df = pd.DataFrame({"col": ["Yes", "No", "Maybe", pd.NA]})
    result = pp.recode_binary_to_int(df, "col", yes_values=["Yes"], no_values=["No"])
    expected = pd.Series([1, 0, pd.NA, pd.NA], name="col", dtype="Int64")
    pdt.assert_series_equal(result["col"], expected)


def test_recode_binary_to_int_df_type_check():
    with pytest.raises(ValueError, match="`df` must be a pandas DataFrame"):
        pp.recode_binary_to_int("not_a_dataframe", "col")


def test_recode_binary_to_int_column_type_check():
    df = pd.DataFrame({"col": ["Yes"]})
    with pytest.raises(ValueError, match="`column` must be a string"):
        pp.recode_binary_to_int(df, 123)


def test_recode_binary_to_int_column_not_found():
    df = pd.DataFrame({"col": ["Yes"]})
    with pytest.raises(ValueError, match="not found in DataFrame"):
        pp.recode_binary_to_int(df, "missing_col")


def test_recode_binary_to_int_yes_values_not_list():
    df = pd.DataFrame({"col": ["Yes"]})
    with pytest.raises(ValueError, match="`yes_values` must be a list of strings"):
        pp.recode_binary_to_int(df, "col", yes_values="Yes")


def test_recode_binary_to_int_no_values_not_list():
    df = pd.DataFrame({"col": ["No"]})
    with pytest.raises(ValueError, match="`no_values` must be a list of strings"):
        pp.recode_binary_to_int(df, "col", no_values="No")


def test_recode_binary_to_int_yes_values_not_strings():
    df = pd.DataFrame({"col": [1]})
    with pytest.raises(ValueError, match="`yes_values` must be a list of strings"):
        pp.recode_binary_to_int(df, "col", yes_values=[1], no_values=["No"])


def test_recode_binary_to_int_no_values_not_strings():
    df = pd.DataFrame({"col": [1]})
    with pytest.raises(ValueError, match="`no_values` must be a list of strings"):
        pp.recode_binary_to_int(df, "col", yes_values=["Yes"], no_values=[1])


def test_recode_binary_to_int_overlap_in_yes_no():
    df = pd.DataFrame({"col": ["Yes"]})
    with pytest.raises(ValueError, match="overlap"):
        pp.recode_binary_to_int(df, "col", yes_values=["Yes"], no_values=["Yes"])


# ------------------------------------------------------------------------------
# testing def normalize_numeric(df, column, new_column)
# ------------------------------------------------------------------------------


def test_normalize_numeric():
    df = pd.DataFrame({"age_code": [1, 5, 13, 999]})
    df = pp.normalize_numeric(df, "age_code", "age_midpoint")
    expected = pd.Series(
        [22.0, 42.0, 85.0, pd.NA], name="age_midpoint", dtype="Float64"
    )
    pdt.assert_series_equal(df["age_midpoint"], expected)


def test_normalize_numeric_raises_on_not_dataframe():
    # new_name only needed for normalize_numeric
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.normalize_numeric("not_a_df", column="age_code", new_column="age")


def test_normalize_numeric_raises_on_column_missing():
    df = pd.DataFrame({"some_other_col": [1, 2, 3]})
    with pytest.raises(KeyError, match="not found in DataFrame"):
        pp.normalize_numeric(df, column="age_code", new_column="age")


def test_normalize_numeric_raises_on_column_wrong_type():
    df = pd.DataFrame({4: [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`column` must be a string, got <class 'int'>"
    ):
        pp.normalize_numeric(df, column=4, new_column="new_col")


def test_normalize_numeric_raises_on_new_column_wrong_type():
    df = pd.DataFrame({"age_code": [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`new_column` must be a string, got <class 'int'>"
    ):
        pp.normalize_numeric(df, column="age_code", new_column=7)


# ------------------------------------------------------------------------------
# testing def convert_implied_decimal(df, column="_BMI", new_column="BMI")
# ------------------------------------------------------------------------------


def test_convert_implied_decimal():
    df = pd.DataFrame({"_BMI5": [2550, 9999, 3000, None]})
    df = pp.convert_implied_decimal(df, column="_BMI5", new_column="BMI")
    expected = pd.Series([25.5, pd.NA, 30.0, pd.NA], name="BMI", dtype="Float64")
    pdt.assert_series_equal(df["BMI"], expected)


def test_convert_implied_decimal_raises_on_not_dataframe():
    # new_name only needed for convert_implied_decimal
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.convert_implied_decimal("not_a_df", column="_bmi", new_column="bmi")


def test_convert_implied_decimal_raises_on_column_missing():
    df = pd.DataFrame({"some_other_col": [1, 2, 3]})
    with pytest.raises(KeyError, match="not found in DataFrame"):
        pp.convert_implied_decimal(df, column="_bmi", new_column="bmi")


def test_convert_implied_decimal_raises_on_column_wrong_type():
    df = pd.DataFrame({4: [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`column` must be a string, got <class 'int'>"
    ):
        pp.convert_implied_decimal(df, column=4, new_column="new_col")


def test_convert_implied_decimal_raises_on_new_column_wrong_type():
    df = pd.DataFrame({"_bmi": [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`new_column` must be a string, got <class 'int'>"
    ):
        pp.convert_implied_decimal(df, column="_bmi", new_column=7)


# ------------------------------------------------------------------------------
# testing recode_bmi_category(df, column="_BMI5CAT", new_column="BMI_CAT")
# ------------------------------------------------------------------------------


def test_recode_bmi_category():
    df = pd.DataFrame({"_BMI5CAT": [1, 2, 3, 4, 5, 99]})
    df = pp.recode_bmi_category(df, "_BMI5CAT", "BMI_CAT")
    expected = ["Underweight", "Normal", "Overweight", "Obese", pd.NA, pd.NA]
    assert df["BMI_CAT"].tolist()[:4] == expected[:4]
    assert df["BMI_CAT"].isna().sum() == 2


def test_recode_bmi_category_raises_on_not_dataframe():
    # new_name only needed for recode_bmi_category
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.recode_bmi_category("not_a_df", column="_BMI5CAT", new_column="BMI_CAT")


def test_recode_bmi_category_raises_on_column_missing():
    df = pd.DataFrame({"some_other_col": [1, 2, 3]})
    with pytest.raises(KeyError, match="not found in DataFrame"):
        pp.recode_bmi_category(df, column="_BMI5CAT", new_column="BMI_CAT")


def test_recode_bmi_category_raises_on_column_wrong_type():
    df = pd.DataFrame({4: [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`column` must be a string, got <class 'int'>"
    ):
        pp.recode_bmi_category(df, column=4, new_column="BMI_CAT")


def test_recode_bmi_category_raises_on_new_column_wrong_type():
    df = pd.DataFrame({"_BMI5CAT": [1, 2, 3]})
    with pytest.raises(
        ValueError, match="`new_column` must be a string, got <class 'int'>"
    ):
        pp.recode_bmi_category(df, column="_BMI5CAT", new_column=7)


# ------------------------------------------------------------------------------
# testing def move_column_to_end(df, column)
# ------------------------------------------------------------------------------
def test_move_column_to_end_moves_column():
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    result = pp.move_column_to_end(df, "b")
    assert list(result.columns) == ["a", "c", "b"]


def test_move_column_to_end_ignores_missing_column():
    df = pd.DataFrame({"a": [1], "b": [2]})
    result = pp.move_column_to_end(df, "z")
    assert list(result.columns) == ["a", "b"]


def test_move_column_to_end_raises_on_non_dataframe():
    with pytest.raises(ValueError, match="`df` must be a pandas DataFrame"):
        pp.move_column_to_end("not_a_df", "a")


def test_move_column_to_end_raises_on_non_string_column():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="`column` must be a string"):
        pp.move_column_to_end(df, 5)


# ------------------------------------------------------------------------------
# testing def def clean_column_names(df)
# ------------------------------------------------------------------------------


def test_clean_column_names_full_words_lowercase():
    df = pd.DataFrame(
        {
            "employment_Out of work <1 year": [0],
            "employment_Out of work 1+ year": [1],
            "race_ethnicity_AI/AN": [0],
            "general health Excellent": [1],
        }
    )
    df_cleaned = pp.clean_column_names(df)

    expected = [
        "employment_out_of_work_less_than_1_year",
        "employment_out_of_work_1plus_year",
        "race_ethnicity_ai_an",
        "general_health_excellent",
    ]
    assert list(df_cleaned.columns) == expected


# ------------------------------------------------------------------------------
# testing def impute_features( df: pd.DataFrame,
#     median_impute_cols: List[str],
#     binary_impute_cols: List[str])
# ------------------------------------------------------------------------------


def test_impute_features_basic_behavior():
    df = pd.DataFrame(
        {
            "age": [25, None, 35],
            "bmi": [22.0, 28.5, None],
            "depression_diagnosed": [1, None, 0],
        }
    )

    result = pp.impute_features(
        df.copy(),
        median_impute_cols=["age", "bmi"],
        binary_impute_cols=["depression_diagnosed"],
    )

    # Confirm no missing values
    assert result["age"].isna().sum() == 0
    assert result["bmi"].isna().sum() == 0
    assert result["depression_diagnosed"].isna().sum() == 0


def test_impute_features_non_dataframe_raises():
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        pp.impute_features(
            "not_a_df", median_impute_cols=["age"], binary_impute_cols=["foo"]
        )


def test_impute_features_missing_column_raises():
    df = pd.DataFrame({"age": [25, 30]})

    # Test missing column in median_impute_cols
    with pytest.raises(ValueError, match="columns were not found in the DataFrame"):
        pp.impute_features(df, median_impute_cols=["bmi"], binary_impute_cols=[])

    # Test missing column in binary_impute_cols
    with pytest.raises(ValueError, match="columns were not found in the DataFrame"):
        pp.impute_features(df, median_impute_cols=[], binary_impute_cols=["bmi"])


def test_impute_features_raises_on_non_dataframe():
    with pytest.raises(ValueError, match="`df` must be a pandas DataFrame"):
        pp.impute_features(
            "not_a_df", median_impute_cols=["bmi"], binary_impute_cols=["age"]
        )


def test_impute_features_raises_on_invalid_median_impute_cols_type():
    df = pd.DataFrame({"bmi": [25, 30], "age": [40, 50]})
    with pytest.raises(
        ValueError, match="`median_impute_cols` must be a list of strings"
    ):
        pp.impute_features(df, median_impute_cols="bmi", binary_impute_cols=["age"])


def test_impute_features_raises_on_invalid_binary_impute_cols_type():
    df = pd.DataFrame({"bmi": [25, 30], "age": [40, 50]})
    with pytest.raises(
        ValueError, match="`binary_impute_cols` must be a list of strings"
    ):
        pp.impute_features(df, median_impute_cols=["bmi"], binary_impute_cols="age")


def test_impute_features_raises_on_missing_columns():
    df = pd.DataFrame({"age": [25, 30]})
    with pytest.raises(ValueError, match="columns were not found in the DataFrame"):
        pp.impute_features(
            df, median_impute_cols=["bmi"], binary_impute_cols=["drink_any"]
        )


# ------------------------------------------------------------------------------
# testing def apply_category_maps(df, category_maps, verbose=False)
# ------------------------------------------------------------------------------
def test_apply_category_maps_basic():
    df = pd.DataFrame(
        {
            "sex": [1, 2, 1, None],
            "bmi_cat": [2, 3, 4, 1],
            "unmapped": ["X", "Y", "Z", "X"],
        }
    )

    category_maps = {
        "sex": {1: "male", 2: "female"},
        "bmi_cat": {1: "underweight", 2: "normal", 3: "overweight", 4: "obese"},
    }

    result = pp.apply_category_maps(df, category_maps)

    assert result["sex"].iloc[0] == "male"
    assert result["sex"].iloc[1] == "female"
    assert result["bmi_cat"].iloc[0] == "normal"
    assert result["bmi_cat"].iloc[2] == "obese"
    assert result["unmapped"].equals(df["unmapped"])  # untouched column


def test_apply_category_maps_basic():
    df = pd.DataFrame(
        {
            "sex": [1, 2, 1, None],
            "bmi_cat": [2, 3, 4, 1],
            "unmapped": ["X", "Y", "Z", "X"],
        }
    )

    category_maps = {
        "sex": {1: "male", 2: "female"},
        "bmi_cat": {1: "underweight", 2: "normal", 3: "overweight", 4: "obese"},
    }

    result, mapped = pp.apply_category_maps(df, category_maps)

    assert result["sex"].iloc[0] == "male"
    assert result["bmi_cat"].iloc[2] == "obese"
    assert "sex" in mapped and "bmi_cat" in mapped
    assert result["unmapped"].equals(df["unmapped"])


def test_apply_category_maps_verbose():
    df = pd.DataFrame(
        {
            "sex": [1, 2, 1, None],
            "bmi_cat": [2, 3, 4, 1],
        }
    )

    category_maps = {
        "sex": {1: "male", 2: "female"},
        "bmi_cat": {1: "underweight", 2: "normal", 3: "overweight", 4: "obese"},
    }

    result, mapped = pp.apply_category_maps(df, category_maps, True)

    assert mapped == ["sex", "bmi_cat"]


def test_apply_category_maps_mixed_types():
    df = pd.DataFrame(
        {
            "smoke_freq": [1, "2", 3, None],
            "educa": [1, 2, 3, 4],
        }
    )

    category_maps = {
        "smoke_freq": {1: "every_day", 2: "some_days", 3: "not_at_all"},
        "educa": {1: "no_school", 2: "elementary", 3: "some_hs", 4: "hs_grad"},
    }

    result, mapped = pp.apply_category_maps(df, category_maps)

    # smoke_freq should not be mapped due to mixed types
    assert "smoke_freq" not in mapped
    assert result["smoke_freq"].equals(df["smoke_freq"])

    # educa should be mapped
    assert result["educa"].iloc[1] == "elementary"
    assert "educa" in mapped


def test_apply_category_maps_invalid_input():
    with pytest.raises(ValueError):
        pp.apply_category_maps("not a dataframe", {})

    with pytest.raises(ValueError):
        pp.apply_category_maps(pd.DataFrame(), "not a dict")


# ------------------------------------------------------------------------------
# testing def prepare_common_features(
#   df: pd.DataFrame, common_features: list[str])
#   -> pd.DataFrame
# ------------------------------------------------------------------------------

sample_df = pd.DataFrame(
    {
        "age": [34, 45, 50, 65],
        "sex": ["Male", "Female", "Female", "Male"],  # categorical
        "educa": ["High school", "College", "High school", "College"],  # categorical
        "bmi": [24.5, 30.1, 28.0, 26.7],  # continuous
        "bmi_cat": ["Normal", "Obese", "Overweight", "Overweight"],  # categorical
        "smoke_100": [1, 0, 0, 1],  # binary
        "exercise_any": [1, 0, 1, 0],  # binary
        "drink_any": [1, 0, 1, 1],  # binary
        "snap_used": [0, 1, 0, 0],  # binary
        "depression_diagnosed": [0, 1, 0, 1],  # binary
        "arthritis": [1, 0, 1, 0],  # binary
        "asthma": [1, 0, 0, 0],  # binary
        "heart_attack": [0, 0, 1, 1],  # binary
        "coronary_heart_disease": [1, 1, 0, 0],  # binary
        "stroke": [0, 1, 0, 1],  # binary
        "veteran": [1, 0, 0, 1],  # binary
        "employment": [
            "Employed",
            "Retired",
            "Unemployed",
            "Unable to work",
        ],  # categorical
        "general_health": ["Good", "Fair", "Excellent", "Poor"],  # categorical
        "race_ethnicity": ["White", "Black", "Hispanic", "Asian"],  # categorical
        "checkup_time": [
            "Within past year",
            "5 or more years ago",
            "Never",
            "Within past 2 years",
        ],  # categorical
        "smoke_freq": [
            "Every day",
            "Not at all",
            "Some days",
            "Every day",
        ],  # categorical
        "diabetes": [0, 1, 0, 1],  # binary
    }
)


common_features = ["age", "sex", "educa", "bmi", "bmi_cat", "smoke_100", "exercise_any"]


def test_prepare_common_features_invalid_df_type():
    with pytest.raises(ValueError, match="`df` must be a pandas DataFrame"):
        pp.prepare_common_features("not a dataframe", common_features)


def test_prepare_common_features_invalid_common_features_type():
    with pytest.raises(ValueError, match="`common_features` must be a list of strings"):
        pp.prepare_common_features(sample_df, "not a list")


def test_prepare_common_features_missing_columns():
    df_missing = sample_df.drop(columns=["bmi_cat"])
    with pytest.raises(
        ValueError, match=re.escape("Missing columns from DataFrame: ['bmi_cat']")
    ):
        pp.prepare_common_features(df_missing, common_features)


def test_prepare_common_features_missing_target():
    df_no_diabetes = sample_df.drop(columns=["diabetes"])
    with pytest.raises(ValueError, match="Missing required target column: 'diabetes'"):
        pp.prepare_common_features(df_no_diabetes, common_features)


def test_prepare_common_features_valid():
    df = pd.DataFrame(
        {
            "year": [2022, 2022, 2022, 2022],
            "age": [25, 35, 45, 55],
            "sex": ["Male", "Female", "Male", "Female"],
            "educa": [1, 2, 3, 4],
            "bmi": [23.5, 27.8, 31.2, 29.9],
            "bmi_cat": [1, 2, 3, 2],
            "smoke_100": [1, 0, 1, 0],
            "smoke_freq": ["Every day", "Some days", "Every day", "Not at all"],
            "exercise_any": [1, 1, 0, 1],
            "drink_any": [1, 0, 1, 0],
            "race_ethnicity": ["White", "Black", "Asian", "Hispanic"],
            "checkup_time": [1, 2, 3, 4],
            "food_insecurity": [5, 4, 3, 2],
            "diabetes": [0, 1, 1, 0],
        }
    )

    features_with_target = [
        "year",
        "age",
        "sex",
        "educa",
        "bmi",
        "bmi_cat",
        "smoke_100",
        "smoke_freq",
        "exercise_any",
        "drink_any",
        "race_ethnicity",
        "checkup_time",
        "food_insecurity",
        "diabetes",
    ]

    result = pp.prepare_common_features(df, features_with_target)

    assert isinstance(result, pd.DataFrame)
    assert "diabetes" in result.columns
    assert set(result["diabetes"].unique()) <= {0, 1}
    assert not result.drop(columns=["diabetes"]).isna().any().any()


def test_prepare_common_features_warns_on_unexpected_binary_values(capfd):
    df = pd.DataFrame(
        {
            "year": [2022, 2022, 2022, 2022],
            "age": [25, 35, 45, 55],
            "sex": ["Male", "Female", "Male", "Female"],
            "educa": [1, 2, 3, 4],
            "bmi": [23.5, 27.8, 31.2, 29.9],
            "bmi_cat": [1, 2, 3, 2],
            "smoke_100": pd.Series([1, 0, "Maybe", 1], dtype="object"),
            "smoke_freq": ["Every day", "Some days", "Every day", "Not at all"],
            "exercise_any": [1, 1, 0, 1],
            "drink_any": [1, 0, 1, 0],
            "race_ethnicity": ["White", "Black", "Asian", "Hispanic"],
            "checkup_time": [1, 2, 3, 4],
            "food_insecurity": [5, 4, 3, 2],
            "diabetes": [0, 1, 1, 0],
        }
    )

    features_with_target = df.columns.tolist()

    result = pp.prepare_common_features(
        df, features_with_target, categorical_cols=None, verbose=True
    )

    # One row with "Maybe" should be dropped
    assert result.shape[0] == 3

    # Read flushed output
    out = capfd.readouterr().out
    assert "Dropped 1 rows due to missing common binary values." in out


def test_prepare_common_features_no_output_when_verbose_false(capfd):
    df = pd.DataFrame(
        {
            "year": [2022, 2022, 2022, 2022],
            "age": [25, 35, 45, 55],
            "sex": ["Male", "Female", "Male", "Female"],
            "educa": [1, 2, 3, 4],
            "bmi": [23.5, 27.8, 31.2, 29.9],
            "bmi_cat": [1, 2, 3, 2],
            "smoke_100": pd.Series([1, 0, "Maybe", 1], dtype="object"),
            "smoke_freq": ["Every day", "Some days", "Every day", "Not at all"],
            "exercise_any": [1, 1, 0, 1],
            "drink_any": [1, 0, 1, 0],
            "race_ethnicity": ["White", "Black", "Asian", "Hispanic"],
            "checkup_time": [1, 2, 3, 4],
            "food_insecurity": [5, 4, 3, 2],
            "diabetes": [0, 1, 1, 0],
        }
    )

    features_with_target = df.columns.tolist()

    result = pp.prepare_common_features(
        df, features_with_target, categorical_cols=None, verbose=False
    )

    # One row with "Maybe" should be dropped
    assert result.shape[0] == 3

    # Read flushed output
    out = capfd.readouterr().out
    assert out == ""
