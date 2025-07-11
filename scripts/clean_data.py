import os
import sys

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src_path = os.path.join(proj_root, "src")
sys.path.insert(0, src_path)

import pandas as pd
from brfss_diabetes.cleaning import clean_brfss
from brfss_diabetes.io import finalize_columns
from brfss_diabetes.preprocessing import recode_binary


def main():
    for year in [2019, 2020, 2021, 2022, 2023]:
        # ----------------------------------------------------------------------
        # 1. Define paths
        # ----------------------------------------------------------------------
        in_path = os.path.join(
            os.path.dirname(__file__), f"../data/subset/brfss_subset_{year}.csv"
        )
        out_path = os.path.join(
            os.path.dirname(__file__), f"../data/cleaned/brfss_cleaned_{year}.csv"
        )

        # ----------------------------------------------------------------------
        # 2. Load subset
        # ----------------------------------------------------------------------
        df = pd.read_csv(in_path)

        # ----------------------------------------------------------------------
        # 3. Output the year, columns, shape before
        # ----------------------------------------------------------------------
        df_before = df
        print(f"\nYear: {year}")
        print(f"Columns before: {df_before.columns}")
        print(f"DataFrame shape before: {df_before.shape}")

        # ----------------------------------------------------------------------
        # 4. Clean the data
        # ----------------------------------------------------------------------
        df = clean_brfss(df, year)

        # ----------------------------------------------------------------------
        # 5. Add a year column
        # ----------------------------------------------------------------------
        df["year"] = year

        # ----------------------------------------------------------------------
        # 6. Finalize columns and their order
        # ----------------------------------------------------------------------
        column_order = [
            "year",  # Survey year
            "age",  # Age group (5-year buckets)
            "SEXVAR",  # Biological sex
            "EDUCA",  # Education level
            "bmi",  # BMI × 100
            "_BMI5CAT",  # BMI category
            "SMOKE100",  # Smoked 100+ cigarettes
            "SMOKDAY2",  # Smoking frequency
            "EXERANY2",  # Any exercise past 30 days
            "DRNKANY5",  # Alcohol use (2019–2021)
            "DRNKANY6",  # Alcohol use (2022–2023)
            "_FRTLT1A",  # Fruit intake (2019, 2021)
            "_VEGESU1",  # Vegetable servings (2019, 2021)
            "FOODSTMP",  # SNAP use
            "SDHFOOD1",  # Food insecurity (2022+)
            "ADDEPEV3",  # Diagnosed depression
            "HAVARTH4",  # Diagnosed arthritis
            "ASTHMA3",  # Diagnosed asthma (NEW)
            "CVDINFR4",  # Heart attack (NEW)
            "CVDCRHD4",  # Coronary heart disease (NEW)
            "CVDSTRK3",  # Stroke
            "CHECKUP1",  # Time since last checkup (NEW)
            "CHCCOPD1",  # Diagnosed COPD
            "CHOLMED3",  # On cholesterol meds
            "TOLDHI2",  # Diagnosed high blood pressure
            "VETERAN3",  # Veteran status
            "EMPLOY1",  # Employment
            "GENHLTH",  # General health
            "PHYSHLTH",  # Days physical health not good
            "MENTHLTH",  # Days mental health not good
            "POORHLTH",  # Days health interfered
            "_IMPRACE",  # Imputed race/ethnicity
            "HLTHPLN1",  # Has health coverage
            "DIABETE4",  # Diabetes (target)
        ]

        df = finalize_columns(df, column_order)

        # ----------------------------------------------------------------------
        # 7. Drop missing diabetes status (since it's the target)
        # ----------------------------------------------------------------------
        df = df.dropna(subset=["DIABETE4"])

        # ----------------------------------------------------------------------
        # 8. snake_case the columns
        # ----------------------------------------------------------------------
        df = df.rename(
            columns={
                "SEXVAR": "sex",
                "EDUCA": "educa",
                "_BMI5CAT": "bmi_cat",
                "SMOKE100": "smoke_100",
                "SMOKDAY2": "smoke_freq",
                "SMOKDAY2.1": "smoke_freq_1",
                "SMOKDAY2.2": "smoke_freq_2",
                "SMOKDAY2.3": "smoke_freq_3",
                "EXERANY2": "exercise_any",
                "DRNKANY5": "drink_any",
                "DRNKANY6": "drink_any",
                "_FRTLT1A": "fruit_low",
                "_VEGESU1": "veg_servings",
                "FOODSTMP": "snap_used",
                "SDHFOOD1": "food_insecurity",
                "ADDEPEV3": "depression_diagnosed",
                "HAVARTH4": "arthritis",
                "ASTHMA3": "asthma",
                "CVDINFR4": "heart_attack",
                "CVDCRHD4": "coronary_heart_disease",
                "CVDSTRK3": "stroke",
                "CHECKUP1": "checkup_time",
                "CHCCOPD1": "copd",
                "CHOLMED3": "cholesterol_meds",
                "TOLDHI2": "high_bp_diagnosed",
                "VETERAN3": "veteran",
                "EMPLOY1": "employment",
                "GENHLTH": "general_health",
                "PHYSHLTH": "physical_unhealthy_days",
                "MENTHLTH": "mental_unhealthy_days",
                "POORHLTH": "poor_health_days",
                "_IMPRACE": "race_ethnicity",
                "HLTHPLN1": "has_health_plan",
                "DIABETE4": "diabetes",
            }
        )

        # ----------------------------------------------------------------------
        # 9. Recode tricky fields
        # ----------------------------------------------------------------------
        binary_recode_map = [
            ("asthma", [1], [2, 7, 9]),
            ("heart_attack", [1], [2, 7, 9]),
            ("coronary_heart_disease", [1], [2, 7, 9]),
        ]

        for col, yes_codes, no_codes in binary_recode_map:
            if col in df.columns:
                df = recode_binary(df, col, yes_codes=yes_codes, no_codes=no_codes)

        # ----------------------------------------------------------------------
        # 9. Make sure the target column "diabetes" is last
        # ----------------------------------------------------------------------
        target = "diabetes"
        if target in df.columns:
            cols = [col for col in df.columns if col != target] + [target]
            df = df[cols]

        # ----------------------------------------------------------------------
        # 10. Output the columns, shape, number of rows lost
        # ----------------------------------------------------------------------
        print(f"Columns after: {df.columns}")
        print(f"DataFrame shape after: {df.shape}")
        print(
            f"Dropped {df_before.shape[0] - df.shape[0]} rows with missing diabetes status."
        )

        # ----------------------------------------------------------------------
        # 11. Save the cleaned DataFrame
        # ----------------------------------------------------------------------
        # Ensure output directories exist
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        df.to_csv(out_path, index=False)
        print(f"Saved clean data to {out_path}")


if __name__ == "__main__":
    main()
