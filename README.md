# Brain Tumor Classification from MRI Image Features with Random Forest

Computer Vision coursework, Informatics Engineering, ITN Malang. Individual project.

This notebook classifies brain MRI scans as **Tumor** or **No Tumor** using a **Random Forest** classifier. The input is a table of statistical and texture features that were already extracted from each MRI image.

![Confusion matrix](confusion_matrix.png)

## Dataset

`Brain Tumor.csv` contains **3,762 images** described by 13 features:

| Class | Count | Share |
|---|---|---|
| No Tumor (0) | 2,079 | 55.26% |
| Tumor (1) | 1,683 | 44.74% |

| Feature group | Features |
|---|---|
| First-order statistics | Mean, Variance, Standard Deviation, Entropy, Skewness, Kurtosis |
| Texture (GLCM) | Contrast, Energy, ASM, Homogeneity, Dissimilarity, Correlation, Coarseness |

Source: https://www.kaggle.com/code/hamzaboulahia

## How it works

1. **Data check:** confirm there are no missing values and review descriptive statistics
2. **Feature cleaning:** drop **Coarseness**, because it has the same value for every image and carries no information
3. **Exploration:** visualize class balance and how Homogeneity, Entropy, and Energy differ between classes
4. **Split:** 80% training and 20% testing, stratified so both sets keep the same class ratio
5. **Training:** Random Forest with 100 trees. No feature scaling is needed, because tree-based models split on value thresholds and are not affected by feature scale.
6. **Evaluation:** accuracy, classification report, confusion matrix, and 5-fold cross-validation
7. **Interpretation:** feature importance from the trained forest

## Results

| Evaluation | Accuracy |
|---|---|
| Test set (753 images) | **99.20%** |
| 5-fold cross-validation | **98.83% ± 0.35%** |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| No Tumor | 0.99 | 1.00 | 0.99 |
| Tumor | 1.00 | 0.98 | 0.99 |

On the test set, all 416 No Tumor images were classified correctly, and 6 of 337 Tumor images were missed.

### Most important features

![Feature importance](feature_importance.png)

**Energy**, **ASM**, **Entropy**, and **Homogeneity** account for about 87% of the model's decisions. Energy and ASM have the same importance because ASM is Energy squared, so they carry the same information.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Google Colab

## How to run

**Google Colab**

1. Upload `Brain Tumor.csv` to Google Drive
2. Open the notebook in Colab and change `BASE_PATH` in the dataset cell to your folder location
3. Run all cells

**Local**

```bash
pip install -r requirements.txt
jupyter notebook 2318006AnaKlasifikasiCitraTumorMetodeRandomForest.ipynb
```

Keep `Brain Tumor.csv` in the same folder as the notebook.

## Limitations

- The features were extracted in advance, so this project does not include the image processing step itself.
- A missed tumor (false negative) is more serious than a false alarm in a medical setting. Recall for the Tumor class should be the main metric to improve.
- This is an educational project and **must not be used for medical diagnosis**.

## Author

Ana Maria Sri Utami
