import pandas as pd
import pytest
from brfss_diabetes.cleaning import (
    clean_common_fields,
    clean_health_days_column,
    clean_year_specific,
    clean_brfss,
)

# ------------------------------------------------------------------------------
# Test clean_common_fields
# ------------------------------------------------------------------------------


def test_clean_common_fields_minimal_input():
    df = pd.DataFrame(
        {
            "DIABETE4": [1, 3, 7],
            "_AGEG5YR": [1, 2, 14],
            "SEXVAR": [1, 2, 1],
            "EDUCA": [1, 4, 9],
            "_BMI5": [2300, 9999, 1800],
            "_BMI5CAT": [1, 4, 2],
            "SMOKE100": [1, 2, 7],
            "EXERANY2": [1, 2, 9],
        }
    )
    cleaned = clean_common_fields(df.copy())
    assert "age" in cleaned
    assert "SEX" in cleaned
    assert "bmi" in cleaned
    assert "BMICAT" in cleaned
    assert cleaned["SEX"].dtype.name == "category"
    assert cleaned["EDUCA"].dtype.name == "category"


def test_clean_common_fields_raises_on_non_dataframe():
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        clean_common_fields("not_a_df")


# ------------------------------------------------------------------------------
# Test clean_health_days_column
# ------------------------------------------------------------------------------


def test_clean_health_days_column_raises_on_not_dataframe():
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        clean_health_days_column("not_a_df", "poor_health_days")


def test_clean_health_days_column_raises_on_not_found_in_dataframe():
    df = pd.DataFrame(
        {
            "_BMI5": [23.00, 12.99, 18.00],
        }
    )
    with pytest.raises(ValueError, match="not found in DataFrame"):
        clean_health_days_column(df, "column")


def test_clean_health_days_column_raises_on_column_wrong_type():
    df = pd.DataFrame(
        {
            "_BMI5": [23.00, 12.99, 18.00],
        }
    )
    with pytest.raises(ValueError, match="`column_name` must be a string"):
        clean_health_days_column(df, 2019)


def test_clean_health_days_column_replaces_88_with_zero():
    df = pd.DataFrame({"poor_health_days": [88.0]})
    result = clean_health_days_column(df, "poor_health_days")
    expected = pd.Series([0.0], name="poor_health_days", dtype="Float64")
    pd.testing.assert_series_equal(result["poor_health_days"], expected)


def test_clean_health_days_column_sets_na_for_77_and_99():
    df = pd.DataFrame({"poor_health_days": [77.0, 99.0, 2.0]})
    result = clean_health_days_column(df, "poor_health_days")
    expected = pd.Series([pd.NA, pd.NA, 2.0], name="poor_health_days", dtype="Float64")
    pd.testing.assert_series_equal(result["poor_health_days"], expected)


def test_clean_health_days_column_sets_missing_flag():
    df = pd.DataFrame({"poor_health_days": [88.0, 77.0, 99.0, 5.0]})
    result = clean_health_days_column(df, "poor_health_days")
    expected_flag = pd.Series(
        [0, 1, 1, 0], name="poor_health_days_missing", dtype="Int64"
    )
    pd.testing.assert_series_equal(result["poor_health_days_missing"], expected_flag)


# def test_clean_health_days_column_behavior():
#     df = pd.DataFrame({"poor_health_days": [88.0, 77.0, 99.0, 2.0, 5.0]})

#     result = clean_health_days_column(df, "poor_health_days")

#     # Check if values are correctly replaced
#     expected_cleaned = pd.Series(
#         [0.0, pd.NA, pd.NA, 2.0, 5.0], name="poor_health_days", dtype="Float64"
#     )
#     pd.testing.assert_series_equal(result["poor_health_days"], expected_cleaned)

#     # Check if missing flag is correct
#     expected_flag = pd.Series(
#         [0, 1, 1, 0, 0], name="poor_health_days_missing", dtype="Int64"
#     )
#     pd.testing.assert_series_equal(result["poor_health_days_missing"], expected_flag)


# ------------------------------------------------------------------------------
# Test clean_year_specific
# ------------------------------------------------------------------------------


def test_clean_year_specific_2019_fields():
    df = pd.DataFrame(
        {
            "DRNKANY5": [1, 2, 9],
            "_FRTLT1A": [1, 2, 1],
            "_VEGESU1": [2550, 9999, 3000],
            "FOODSTMP": [1, 2, 9],
        }
    )
    result = clean_year_specific(df.copy(), 2019)
    assert "drink_any" in result
    assert "fruit_low" in result
    assert "veg_servings" in result
    assert result["fruit_low"].dtype.name == "category"


def test_clean_year_specific_raises_on_bad_inputs():
    df = pd.DataFrame({"DRNKANY5": [1]})
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        clean_year_specific("not_a_df", 2019)
    with pytest.raises(ValueError, match="`year` must be an int"):
        clean_year_specific(df, "2019")


def test_clean_year_specific_2023_fields():
    df = pd.DataFrame(
        {"DRNKANY6": [1, 2, 9], "FOODSTMP": [1, 2, 9], "SDHFOOD1": [1, 3, 5]}
    )
    result = clean_year_specific(df.copy(), 2023)

    # Check derived column
    assert "drink_any" in result
    assert "snap_used" in result
    assert "food_insecurity" in result

    # Check types and categories
    assert result["food_insecurity"].dtype.name == "category"
    expected_categories = ["Always", "Usually", "Sometimes", "Rarely", "Never"]
    assert set(result["food_insecurity"].dropna().unique()).issubset(
        set(expected_categories)
    )


def test_clean_year_specific_depression_mapping():
    df = pd.DataFrame(
        {
            "ADDEPEV3": [1, 2, 7, 9],  # for depression
            "HAVARTH4": [1, 1, 1, 1],  # placeholder
            "CVDSTRK3": [1, 1, 1, 1],  # placeholder
            "VETERAN3": [1, 1, 1, 1],  # placeholder
            "DRNKANY6": [1, 1, 1, 1],  # required
            "FOODSTMP": [1, 1, 1, 1],  # required
            "SDHFOOD1": [1, 1, 1, 1],  # required
            "SMOKDAY2.3": [1, 1, 1, 1],  # required
        }
    )
    result = clean_year_specific(df.copy(), 2023)
    assert "depression_diagnosed" in result.columns
    assert set(result["depression_diagnosed"].dropna().unique()) <= {"Yes", "No"}


def test_clean_year_specific_handles_arthritis():
    df = pd.DataFrame(
        {
            "HAVARTH4": [1, 2, 7, 9],  # for arthritis
            "ADDEPEV3": [1, 1, 1, 1],  # placeholder
            "CVDSTRK3": [1, 1, 1, 1],  # placeholder
            "VETERAN3": [1, 1, 1, 1],  # placeholder
            "DRNKANY6": [1, 1, 1, 1],  # required
            "FOODSTMP": [1, 1, 1, 1],  # required
            "SDHFOOD1": [1, 1, 1, 1],  # required
            "SMOKDAY2.3": [1, 1, 1, 1],  # required
        }
    )
    result = clean_year_specific(df.copy(), 2023)
    assert "arthritis" in result.columns
    assert set(result["arthritis"].dropna().unique()) <= {"Yes", "No"}


def test_clean_year_specific_handles_veteran():
    df = pd.DataFrame(
        {
            "VETERAN3": [1, 2, 7, 9],  # for veteran status
            "ADDEPEV3": [1, 1, 1, 1],  # placeholder
            "HAVARTH4": [1, 1, 1, 1],  # placeholder
            "CVDSTRK3": [1, 1, 1, 1],  # placeholder
            "DRNKANY6": [1, 1, 1, 1],  # required
            "FOODSTMP": [1, 1, 1, 1],  # required
            "SDHFOOD1": [1, 1, 1, 1],  # required
            "SMOKDAY2.3": [1, 1, 1, 1],  # required
        }
    )
    result = clean_year_specific(df.copy(), 2023)
    assert "veteran" in result.columns
    assert set(result["veteran"].dropna().unique()) <= {"Yes", "No"}


def test_clean_year_specific_handles_stroke():
    df = pd.DataFrame(
        {
            "CVDSTRK3": [1, 2, 7, 9],  # for stroke
            "ADDEPEV3": [1, 1, 1, 1],  # placeholder
            "HAVARTH4": [1, 1, 1, 1],  # placeholder
            "VETERAN3": [1, 1, 1, 1],  # placeholder
            "DRNKANY6": [1, 1, 1, 1],  # required
            "FOODSTMP": [1, 1, 1, 1],  # required
            "SDHFOOD1": [1, 1, 1, 1],  # required
            "SMOKDAY2.3": [1, 1, 1, 1],  # required
        }
    )
    result = clean_year_specific(df.copy(), 2023)
    assert "stroke" in result.columns
    assert set(result["stroke"].dropna().unique()) <= {"Yes", "No"}


def test_clean_year_specific_handles_smoke_freq_variant():
    df = pd.DataFrame(
        {
            "SMOKDAY2.3": [1, 2, 3, 7],  # smoke frequency variant
            "ADDEPEV3": [1, 1, 1, 1],  # placeholder
            "HAVARTH4": [1, 1, 1, 1],  # placeholder
            "CVDSTRK3": [1, 1, 1, 1],  # placeholder
            "VETERAN3": [1, 1, 1, 1],  # placeholder
            "DRNKANY6": [1, 1, 1, 1],  # required
            "FOODSTMP": [1, 1, 1, 1],  # required
            "SDHFOOD1": [1, 1, 1, 1],  # required
        }
    )
    result = clean_year_specific(df.copy(), 2023)
    assert "smoke_freq_3" in result.columns
    assert set(result["smoke_freq_3"].dropna().unique()) <= {
        "Every day",
        "Some days",
        "Not at all",
    }


# ------------------------------------------------------------------------------
# Test clean_brfss
# ------------------------------------------------------------------------------


def test_clean_brfss_end_to_end():
    df = pd.DataFrame(
        {
            "DIABETE4": [1, 2, 7],
            "_AGEG5YR": [1, 2, 14],
            "SEXVAR": [1, 2, 1],
            "EDUCA": [3, 5, 9],
            "_BMI5": [2200, 9999, 1800],
            "_BMI5CAT": [2, 3, 1],
            "SMOKE100": [1, 2, 7],
            "EXERANY2": [1, 2, 9],
            "DRNKANY5": [1, 2, 9],
            "_FRTLT1A": [1, 2, 1],
            "_VEGESU1": [1500, 9000, 3000],
            "FOODSTMP": [1, 2, 9],
        }
    )

    result = clean_brfss(df.copy(), 2019)
    assert "year" in result
    assert "age" in result
    assert "drink_any" in result
    assert "veg_servings" in result
    assert isinstance(result["SEX"].dtype, pd.CategoricalDtype)


def test_clean_brfss_raises_on_not_dataframe():
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        clean_brfss("not_a_df", year=2023)


def test_clean_brfss_raises_on_year_not_an_int():
    df = pd.DataFrame(
        {
            "DIABETE4": [1, 2, 7],
            "_AGEG5YR": [1, 2, 14],
            "SEXVAR": [1, 2, 1],
            "EDUCA": [3, 5, 9],
            "_BMI5": [2200, 9999, 1800],
            "_BMI5CAT": [2, 3, 1],
            "SMOKE100": [1, 2, 7],
            "EXERANY2": [1, 2, 9],
            "DRNKANY5": [1, 2, 9],
            "_FRTLT1A": [1, 2, 1],
            "_VEGESU1": [1500, 9000, 3000],
            "FOODSTMP": [1, 2, 9],
        }
    )
    with pytest.raises(ValueError, match="must be an int"):
        clean_brfss(df, year="2023")


def test_clean_common_fields_full_mapping():
    df = pd.DataFrame(
        {
            "DIABETE4": [1, 2],  # diabetes diagnosis
            "_AGEG5YR": [1, 2],  # age group
            "SEXVAR": [1, 2],  # biological sex
            "EDUCA": [1, 4],  # education level
            "_BMI5": [2300, 2500],  # raw BMI x100
            "_BMI5CAT": [1, 4],  # BMI category
            "SMOKE100": [1, 2],  # smoked 100 cigarettes
            "EXERANY2": [1, 2],  # exercised past 30 days
            "HAVARTH5": [1, 2],  # arthritis
            "CVDSTRK3": [1, 2],  # stroke
            "EMPLOY1": [1, 2],  # employment
            "GENHLTH": [1, 2],  # general health
            "_IMPRACE": [1, 2],  # race/ethnicity
            "CHECKUP1": [1, 2],  # checkup time
        }
    )

    result = clean_common_fields(df)

    expected_columns = [
        "DIABETE4",  # original field preserved
        "age",  # derived from _AGEG5YR
        "SEXVAR",  # unchanged
        "EDUCA",  # unchanged
        "bmi",  # derived from _BMI5
        "_BMI5CAT",  # unchanged
        "SMOKE100",  # unchanged
        "EXERANY2",  # unchanged
        "HAVARTH5",  # unchanged
        "CVDSTRK3",  # unchanged
        "EMPLOY1",  # unchanged
        "GENHLTH",  # unchanged
        "_IMPRACE",  # unchanged
        "CHECKUP1",  # unchanged
    ]

    for col in expected_columns:
        assert col in result.columns, f"Missing expected column: {col}"
