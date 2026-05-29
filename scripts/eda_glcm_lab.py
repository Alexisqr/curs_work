from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from skimage.feature import graycomatrix
from skimage.feature import graycoprops

import matplotlib.pyplot as plt


dataset_dir = r"D:\5 курс\2 сим\Курсова\project\clean\clean_cat"


rows = []


dataset_dir = Path(dataset_dir)

classes = [
    d for d in dataset_dir.iterdir()
    if d.is_dir()
]


for class_dir in classes:

    class_name = class_dir.name

    print(f"\nProcessing: {class_name}")

    images = []

    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
        images.extend(class_dir.glob(ext))

    print(f"Found images: {len(images)}")

    processed = 0

    for img_path in images:

        try:

            img = cv2.imdecode(
                np.fromfile(str(img_path), dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if img is None:
                print(f"Could not read: {img_path.name}")
                continue


            lab = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2LAB
            )

            L, A, B = cv2.split(lab)

            l_mean = np.mean(L)
            a_mean = np.mean(A)
            b_mean = np.mean(B)

 
            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.resize(
                gray,
                (128, 128)
            )

            glcm = graycomatrix(
                gray,
                distances=[1],
                angles=[0],
                levels=256,
                symmetric=True,
                normed=True
            )

            contrast = graycoprops(
                glcm,
                "contrast"
            )[0, 0]

            homogeneity = graycoprops(
                glcm,
                "homogeneity"
            )[0, 0]

            energy = graycoprops(
                glcm,
                "energy"
            )[0, 0]

            correlation = graycoprops(
                glcm,
                "correlation"
            )[0, 0]

         
            rows.append({

                "class": class_name,

                "L_mean": l_mean,
                "A_mean": a_mean,
                "B_mean": b_mean,

                "contrast": contrast,
                "homogeneity": homogeneity,
                "energy": energy,
                "correlation": correlation

            })

            processed += 1

        except Exception as e:

            print(f"ERROR: {img_path.name}")
            print(e)

            continue

    print(f"Processed successfully: {processed}")


df = pd.DataFrame(rows)

print("\nDone")
print(df.head())

print("\nTotal rows:")
print(len(df))

csv_path = "glcm_lab_features_cat.csv"

df.to_csv(
    csv_path,
    index=False
)

print("\nSaved CSV:")
print(csv_path)



features = [

    "L_mean",
    "A_mean",
    "B_mean",

    "contrast",
    "homogeneity",
    "energy",
    "correlation"
]


for feature in features:

    plt.figure(figsize=(10, 6))

    df.boxplot(
        column=feature,
        by="class",
        rot=45
    )

    plt.title(f"{feature} by class")

    plt.suptitle("")

    plt.xlabel("Class")

    plt.ylabel(feature)

    plt.tight_layout()

    save_name = f"{feature}_boxplot_cat.png"

    plt.savefig(
        save_name,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Saved: {save_name}")

    plt.show()

    plt.close()


print("\nALL DONE")