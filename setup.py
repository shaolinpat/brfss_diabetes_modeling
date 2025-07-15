# setup.py

from setuptools import setup, find_packages

setup(
    name="brfss_diabetes",
    version="0.2.1",
    packages=find_packages(include=["brfss_diabetes", "brfss_diabetes.*"]),
    install_requires=[
        "pandas",
        "scikit-learn",
        "xgboost",
        "matplotlib",
        "seaborn",
        "shap",
        "numpy",
    ],
    include_package_data=True,
    description="Predict diabetes risk using BRFSS survey data",
    author="Patrick Beach",
    author_email="patrick.beach@gmail.com",
    license="MIT",
    python_requires=">=3.11",
)
