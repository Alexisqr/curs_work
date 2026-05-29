# Animal Skin Disease Dataset Card

---

# 1. Dataset Overview

## Dataset Name

Animal Skin Disease

## Purpose

This dataset was created for the development and evaluation of computer vision models for animal skin disease classification.

## Task Type

- Multi-class image classification

## Target Species

- Dogs
- Cats

---

# 2. Classes

| Class       | Description               |
| ----------- | ------------------------- |
| healthy     | Healthy skin              |
| dermatitis  | Inflammatory skin disease |
| ringworm    | Fungal skin infection     |
| demodicosis | Demodex mite infestation  |
| mange       | Sarcoptic mange           |
| pyoderma    | Bacterial skin infection  |

---

# 3. Dataset Sources

Images were collected from the following sources:

- https://www.kaggle.com/datasets/yashmotiani/dogs-skin-disease-dataset

- https://www.kaggle.com/datasets/youssefmohmmed/dogs-skin-diseases-image-dataset

- https://www.kaggle.com/datasets/smadive/pet-disease-images

- https://www.kaggle.com/datasets/vekified/cat-skin-disease-v3

- several images were uploaded by own pen using google search

## Data Collection Period

26.05.2026-27.05.2026

---

# 4. Annotation Process

## Annotation Method

Images were annotated manually using:

- Label Studio
- Roboflow
- Manual folder-based labeling`

## Annotation Rules

Classification was based on:

- skin redness,
- hair loss,
- crusts,
- lesions,
- texture abnormalities,
- scaling,
- inflammation patterns.

## Inter-Annotator Validation

A subset of images was additionally reviewed using:

- LLM-assisted labeling

---

# 5. Data Cleaning Pipeline

## 5.1 Duplicate Removal

Method used:

- Perceptual hashing

Removed duplicates:

- 879 in dog dataset
- 177 in cat dataset

---

## 5.2 Image Quality Filtering (BIQA)

Removed:

- blurry images,
- corrupted images,
- low-resolution images.

Threshold: 60

To improve dataset quality, a BIQA filtering stage was applied using the BRISQUE metric from the `pyiqa` library.

Each image from the deduplicated dataset was evaluated automatically:

```python
metric = pyiqa.create_metric('brisque')
```

---

## 5.3 Outlier Detection

Outliers were detected using:

- CNN Autoencoder reconstruction error.

Images with reconstruction error above:
`95th percentile (0.00564)`

were moved to:
`rejected_outlier/`

Removed outliers:
`158 images`

---

# 6. Dataset Statistics

## DOG

### Total Images

`[3566]`

### Class Distribution

| Class       | Images   |
| ----------- | -------- |
| demodicosis | `[828]`  |
| dermatitis  | `[939]`  |
| healthy     | `[329]`  |
| mange       | `[64]`   |
| pyoderma    | `[35]`   |
| ringworm    | `[1371]` |

## CAT

### Total Images

`[1040]`

### Class Distribution

| Class      | Images  |
| ---------- | ------- |
| dermatitis | `[222]` |
| healthy    | `[223]` |
| mange      | `[279]` |
| ringworm   | `[316]` |

---

# 7. Feature Analysis

## Extracted Features

### Texture Features (GLCM)

- contrast
- homogeneity
- energy
- correlation

### Color Features (LAB)

- L_mean
- A_mean
- B_mean

## Findings

GLCM and LAB analysis demonstrated statistically different distributions between disease classes, indicating that the classification task is visually meaningful.

Generated visualizations:

- boxplots,
- texture analysis charts,
- LAB feature distributions.

---

# 8. Dataset Split

The dataset was split using stratified sampling.

| Split      | Percentage |
| ---------- | ---------- |
| Train      | 70%        |
| Validation | 15%        |
| Test       | 15%        |

Stratification preserved class proportions across all subsets.

---

# 9. Inter-Annotator Agreement

## Method

Cohen’s Kappa coefficient.

## Results

| Metric             | Value    |
| ------------------ | -------- |
| Agreement Accuracy | `0.5066` |
| Cohen’s Kappa      | `0.3474` |

## Interpretation

The agreement between manual labels and LLM-generated labels was relatively low.

Example:

- κ < 0.40 → weak agreement
- κ = 0.40–0.60 → moderate agreement
- κ > 0.60 → strong agreement

The obtained result:
`κ = 0.3474`

indicates weak-to-moderate agreement between annotators.

Most disagreements were observed between visually similar skin diseases such as dermatitis, pyoderma, and ringworm.

---

# 10. Limitations

Potential limitations of the dataset:

- class imbalance,
- mixed image quality,
- varying illumination conditions,
- visually similar diseases,
- predominance of short-haired animals,
- noisy internet images,
- possible annotation ambiguity.

---

# 11. Intended Use

This dataset is intended for:

- academic research,
- machine learning experiments,
- veterinary AI applications,
- educational purposes.

## Not Intended For

This dataset should not be used as a standalone diagnostic system without professional veterinary supervision.

---

# 12. Ethical Considerations

- Images were collected from publicly available sources.
- No personal human data is included.
- Dataset is intended for research and educational use only.

---

# 13. License

License:
`Research-only use`

---

# 14. Citation

```bibtex
@dataset{animal_skin_dataset,
  title={Animal Skin Disease Dataset},
  author={[Oleksandra Hrytsyuk]},
  year={[2026]},
  note={Dataset for veterinary dermatology image classification}
}
```
