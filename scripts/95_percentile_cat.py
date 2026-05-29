print("SCRIPT STARTED")
from pathlib import Path
import shutil
import pandas as pd


csv_path = r"D:\5 курс\2 сим\Курсова\project\outlier_scores_cat.csv"


rejected_dir = r"D:\5 курс\2 сим\Курсова\project\rejected_outlier\rejected_outlier_cat"


clean_dir = r"D:\5 курс\2 сим\Курсова\project\clean\clean_cat"

df = pd.read_csv(csv_path)

print("Total images:", len(df))

threshold = df["reconstruction_error"].quantile(0.95)

print("\n95 percentile threshold:")
print(threshold)

rejected_dir = Path(rejected_dir)
clean_dir = Path(clean_dir)

rejected_dir.mkdir(
    parents=True,
    exist_ok=True
)

clean_dir.mkdir(
    parents=True,
    exist_ok=True
)

kept = 0
rejected = 0

for _, row in df.iterrows():

    img_path = Path(row["path"])

    if not img_path.exists():
        continue

    class_name = row["class"]
    error = row["reconstruction_error"]

    # OUTLIER
    if error > threshold:

        dst = rejected_dir / class_name

        dst.mkdir(
            parents=True,
            exist_ok=True
        )

        new_name = (
            f"{error:.5f}_"
            f"{img_path.name}"
        )

        shutil.copy(
            img_path,
            dst / new_name
        )

        rejected += 1


    else:

        dst = clean_dir / class_name

        dst.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy(
            img_path,
            dst / img_path.name
        )

        kept += 1


print("\nDone")

print(f"\nKept images: {kept}")
print(f"Rejected outliers: {rejected}")

print("\nClean dataset:")
print(clean_dir)

print("\nRejected outliers:")
print(rejected_dir)