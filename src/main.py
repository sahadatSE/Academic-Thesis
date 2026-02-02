import sys
import os

# Ensure project root is in Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.load_dataset import load_dataset


def main():
    df, a, b, y = load_dataset()

    print("✅ Dataset loaded successfully")
    print("Total samples:", len(df))
    print("Columns:", [a, b, y])
    print("\nSample rows:")
    print(df.head())


if __name__ == "__main__":
    main()
