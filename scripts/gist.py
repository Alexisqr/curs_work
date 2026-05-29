import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("brisque_scores_dogs_threshold=60.csv")

plt.figure(figsize=(8, 5))

plt.hist(df["brisque_score"], bins=30)

plt.axvline(60, linestyle="--")

plt.xlabel("BRISQUE score")
plt.ylabel("Number of images")
plt.title("Distribution of BRISQUE scores")

plt.tight_layout()
plt.show()