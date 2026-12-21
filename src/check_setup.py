"""
Check that your computer is ready to run the project.

Run from the project root:
    python src/check_setup.py

It only uses the Python standard library at the top, so it still works (and
tells you what is missing) when the required packages are not installed.
"""

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "pptx": "python-pptx",
    "notebook": "notebook (part of jupyter)",
}


def main():
    all_ok = True

    print(f"Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        print("  [PROBLEM] Python 3.9 or newer is required.")
        all_ok = False
    print(f"Python executable: {sys.executable}")
    if sys.prefix == sys.base_prefix:
        print("  [WARNING] No virtual environment is active. See docs/STEP_BY_STEP_GUIDE.md, section 4.")

    print("\nPackages:")
    for module_name, pip_name in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"  [OK]      {pip_name:<28} {version}")
        except ImportError:
            print(f"  [MISSING] {pip_name:<28} -> run: pip install -r requirements.txt")
            all_ok = False

    dataset_dir = PROJECT_ROOT / "dataset"
    expected = dataset_dir / "Churn_Modelling.csv"
    csv_files = sorted(dataset_dir.glob("*.csv"))
    print("\nDataset:")
    if expected.exists():
        print(f"  [OK]      {expected.relative_to(PROJECT_ROOT)}")
    elif len(csv_files) == 1:
        print(f"  [OK]      {csv_files[0].relative_to(PROJECT_ROOT)} (will be used)")
    else:
        print(f"  [MISSING] {expected.relative_to(PROJECT_ROOT)} -> see dataset/README.md")
        all_ok = False

    print("\nResult:", "everything is ready." if all_ok else "please fix the items marked above.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
