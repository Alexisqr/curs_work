from pathlib import Path
import shutil
import pandas as pd

csv_path = r"D:\5 курс\2 сим\Курсова\project\outlier_scores.csv"

output_dir = r"D:\5 курс\2 сим\Курсова\project\anomaly_examples"

top_n = 30


df = pd.read_csv(csv_path)

df = df.sort_values(
    by="reconstruction_error",
    ascending=False
)

top_df = df.head(top_n)

print(top_df.head())


output_dir = Path(output_dir)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

copied = 0
deleted = 0

for _, row in top_df.iterrows():

    img_path = Path(row["path"])

    if img_path.exists():

        new_name = (
            f"{row['reconstruction_error']:.5f}_"
            f"{img_path.name}"
        )

        anomaly_path = output_dir / new_name


        shutil.copy(
            img_path,
            anomaly_path
        )

        copied += 1

        img_path.unlink()

        deleted += 1


print("\nDone")
print(f"Copied to anomalies: {copied}")
print(f"Deleted from dataset: {deleted}")

print("\nSaved anomalies to:")
print(output_dir)