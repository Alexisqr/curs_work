from pathlib import Path
import shutil
import pandas as pd

src_dir = r"D:\5 курс\2 сим\Курсова\project\image_for_llm"

dst_dir = r"D:\5 курс\2 сим\Курсова\project\dataset_anonymous"

mapping_csv = r"D:\5 курс\2 сим\Курсова\project\mapping.csv"

src_dir = Path(src_dir)
dst_dir = Path(dst_dir)

dst_dir.mkdir(parents=True, exist_ok=True)

rows = []

counter = 1

for img_path in src_dir.rglob("*.*"):

    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    new_name = f"img_{counter:04d}{img_path.suffix.lower()}"

    shutil.copy(
        img_path,
        dst_dir / new_name
    )

    rows.append({
        "original_name": img_path.name,
        "anonymous_name": new_name,
        "true_class": img_path.parent.name
    })

    counter += 1

df = pd.DataFrame(rows)

df.to_csv(mapping_csv, index=False)

print("Done")
print("Anonymous dataset:", dst_dir)
print("Mapping CSV:", mapping_csv)