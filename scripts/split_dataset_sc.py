from pathlib import Path
import shutil

import pandas as pd

from sklearn.model_selection import train_test_split


dataset_dir = r"D:\5 курс\2 сим\Курсова\project\clean\clean_cat"

output_dir = r"D:\5 курс\2 сим\Курсова\project\final\split_dataset_cat"


dataset_dir = Path(dataset_dir)
output_dir = Path(output_dir)

rows = []

classes = [
    d for d in dataset_dir.iterdir()
    if d.is_dir()
]

for class_dir in classes:

    class_name = class_dir.name

    images = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:

        images.extend(class_dir.glob(ext))

    for img_path in images:

        rows.append({

            "path": str(img_path),
            "class": class_name

        })


df = pd.DataFrame(rows)

print("\nTotal images:")
print(len(df))

print("\nClass distribution:")
print(df["class"].value_counts())


train_df, temp_df = train_test_split(

    df,

    test_size=0.30,

    stratify=df["class"],

    random_state=42
)


val_df, test_df = train_test_split(

    temp_df,

    test_size=0.50,

    stratify=temp_df["class"],

    random_state=42
)

print("\nSplit sizes:")

print(f"Train: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")

train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("\nSaved CSV files")

splits = {

    "train": train_df,
    "val": val_df,
    "test": test_df
}


for split_name, split_df in splits.items():

    print(f"\nCreating: {split_name}")

    for _, row in split_df.iterrows():

        img_path = Path(row["path"])

        class_name = row["class"]

        dst_dir = (
            output_dir /
            split_name /
            class_name
        )

        dst_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy(
            img_path,
            dst_dir / img_path.name
        )


print("\nALL DONE")

print("\nDataset saved to:")
print(output_dir)