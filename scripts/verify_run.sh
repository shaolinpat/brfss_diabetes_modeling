#!/usr/bin/env bash

# Exit immediately if a command fails
set -e

echo "Installing brfss_diabetes as an editable package..."
pip install -e .

################################################################################
# BRFSS Diabetes Classifier: VERIFY FULL PIPELINE 
################################################################################

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
TEST_DIR=~/brfss_test

################################################################################
# 0. Create Fresh Test Folder
################################################################################
rm -rf "$TEST_DIR"
cp -r "$PROJECT_ROOT" "$TEST_DIR"
cd "$TEST_DIR"

################################################################################
# 1. Load Conda Shell Functions
################################################################################
source "$(conda info --base)/etc/profile.d/conda.sh"

################################################################################
# 2. Deactivate Any Active Conda Env (optional and safe)
################################################################################
conda deactivate || true

################################################################################
# 3. Create and Activate Test Conda Environment
################################################################################
echo "=== CREATING TEST CONDA ENVIRONMENT ==="
conda create -n brfss_test python=3.11 -y
conda activate brfss_test

################################################################################
# 4. Install Requirements
################################################################################
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .

################################################################################
# 5. Check Required Files Exist
################################################################################
echo "=== VERIFYING REQUIRED FILES EXIST ==="
REQUIRED_FILES=(
    "requirements.txt"
    "environment.yml"
    "notebooks/00_logistic_regression_all_years.ipynb"
    "notebooks/01_xgboost_2022_2023.ipynb"
    "scripts/clean_data.py"
    "scripts/load_data.py"
    "brfss_diabetes/cleaning.py"
    "tests/test_cleaning.py"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$file" ]]; then
        echo "Missing required file: $file"
        exit 1
    fi
    echo "Found: $file"
done

################################################################################
# 6. Execute Notebooks
################################################################################
echo "=== RUNNING NOTEBOOKS ==="
jupyter nbconvert --to html --execute notebooks/00_logistic_regression_all_years.ipynb --output test_00.html
jupyter nbconvert --to html --execute notebooks/01_xgboost_2022_2023.ipynb --output test_01.html
echo "Notebooks executed: test_00.html and test_01.html created"

################################################################################
# 7. Run Unit Tests
################################################################################
echo "=== RUNNING UNIT TESTS ==="
pytest tests/

################################################################################
# 8. Clean Up
################################################################################
conda deactivate
conda env remove -n brfss_test -y

################################################################################
# Done!
################################################################################
echo
echo "All tests passed successfully under Conda!"