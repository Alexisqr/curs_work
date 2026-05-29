import shutil
from pathlib import Path

import pandas as pd
import pyiqa

metric = pyiqa.create_metric('brisque')

src_root = Path(r"D:\5 курс\2 сим\Курсова\project\raw\deduplicated_cat")

filtered_root = Path(r"D:\5 курс\2 сим\Курсова\project\filtered_biqa\filtered_cat")
rejected_root = Path(r"D:\5 курс\2 сим\Курсова\project\rejected_biqa\rejected_biqa_cat")

threshold = 60

rows = []

for class_folder in src_root.iterdir():

    if class_folder.is_dir():

        filtered_class = filtered_root / class_folder.name
        rejected_class = rejected_root / class_folder.name

        filtered_class.mkdir(parents=True, exist_ok=True)
        rejected_class.mkdir(parents=True, exist_ok=True)

        for img_path in class_folder.iterdir():

            try:

                score = metric(str(img_path)).item()

                rows.append({
                    "filename": img_path.name,
                    "class": class_folder.name,
                    "brisque_score": score
                })

                if score <= threshold:

                    shutil.copy(
                        img_path,
                        filtered_class / img_path.name
                    )

                else:

                    shutil.copy(
                        img_path,
                        rejected_class / img_path.name
                    )

            except Exception as e:

                print(f"Error: {img_path}")
                print(e)

df = pd.DataFrame(rows)

df.to_csv(
    r"D:\5 курс\2 сим\Курсова\project\brisque_scores_cat.csv",
    index=False
)

print("Done")