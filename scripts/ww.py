from pathlib import Path
import pandas as pd

# ДЕ ЛЕЖИТЬ DATASET
dataset_root = Path(
    r"D:\5 курс\2 сим\Курсова\project\animal_skin_disease\dataset"
)

rows = []

# dog / cat
for animal_dir in dataset_root.iterdir():

    if animal_dir.is_dir():

        animal = animal_dir.name

        # папки класів
        for class_dir in animal_dir.iterdir():

            if class_dir.is_dir():

                class_name = class_dir.name

                # всі картинки
                for img_path in class_dir.glob("*.*"):

                    # ВІДНОСНИЙ шлях
                    relative_path = img_path.relative_to(dataset_root)

                    rows.append({
                        "filepath": str(relative_path).replace("\\", "/"),
                        "animal": animal,
                        "class": class_name
                    })

df = pd.DataFrame(rows)

print(df.head())
print()
print("Total images:", len(df))

# ЗБЕРЕГТИ CSV
save_path = dataset_root / "annotations.csv"

df.to_csv(save_path, index=False)

print("\nSaved:")
print(save_path)