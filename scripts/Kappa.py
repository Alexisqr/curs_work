import pandas as pd

from sklearn.metrics import (
    cohen_kappa_score,
    accuracy_score
)


mapping_csv = r"D:\5 курс\2 сим\Курсова\project\mapping.csv"

outlier_csv = r"D:\5 курс\2 сим\Курсова\project\outlier_scores_dog.csv"

llm_csv = r"D:\5 курс\2 сим\Курсова\project\llm_labels_2.csv"


mapping_df = pd.read_csv(mapping_csv)

outlier_df = pd.read_csv(outlier_csv)

llm_df = pd.read_csv(llm_csv)


merged = mapping_df.merge(
    llm_df,
    on="anonymous_name"
)


merged = merged.merge(
    outlier_df[
        [
            "filename",
            "class",
            "reconstruction_error"
        ]
    ],
    left_on="original_name",
    right_on="filename",
    how="left"
)


print("\nMerged:")
print(merged.head())


merged["match"] = (
    merged["class"] ==
    merged["llm_label"]
)


accuracy = accuracy_score(
    merged["class"],
    merged["llm_label"]
)

print("\nAgreement / Accuracy:")
print(round(accuracy, 4))


kappa = cohen_kappa_score(
    merged["class"],
    merged["llm_label"]
)

print("\nCohen's Kappa:")
print(round(kappa, 4))


disagreements = merged[
    merged["match"] == False
]

print("\nDisagreements:")
print(disagreements.head(20))


print("\nAverage reconstruction error:")

print(
    merged.groupby("match")[
        "reconstruction_error"
    ].mean()
)


merged.to_csv(
    r"D:\5 курс\2 сим\Курсова\project\merged_results.csv",
    index=False
)

disagreements.to_csv(
    r"D:\5 курс\2 сим\Курсова\project\disagreements.csv",
    index=False
)

print("\nSaved:")
print("merged_results.csv")
print("disagreements.csv")