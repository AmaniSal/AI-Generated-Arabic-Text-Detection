# AI-Generated Arabic Text Detection

This project is part of the MSIS-822 course. The main goal is to classify Arabic academic abstracts as human-written or AI-generated using machine learning and deep learning.

## Dataset

The dataset was collected from Hugging Face:

[KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)

The dataset contains three splits:

- `by_polishing`: 2,851 samples
- `from_title`: 2,963 samples
- `from_title_and_content`: 2,574 samples

Each original row contains one human abstract and four AI-generated abstracts from ALLAM, JAIS, LLaMA, and OpenAI.

After organizing the dataset:

- Human texts: 8,388
- AI texts: 33,552
- Total texts: 41,940

The project uses binary classification with two labels: `Human` and `AI`.

## Phase 1: Project Setup and Data Acquisition

In this phase, I completed the following tasks:

- Created the GitHub repository and project folders.
- Loaded the dataset from Hugging Face.
- Saved the original dataset in the `data/raw` folder.
- Checked missing values, empty texts, and duplicate rows.
- Combined the three dataset splits.
- Organized and labeled the Human and AI texts.

The final dataset contains 41,940 texts.

Output: `phase1_dataset.csv`

## Phase 2: Exploratory Data Analysis (EDA)

In this phase, I explored the differences between Human and AI texts without changing the original text content.

The analysis included:

- Average word length
- Average sentence length
- Type-Token Ratio (TTR)
- Function words
- Punctuation count
- Specific term frequency
- Word clouds
- Common bigrams
- Comparison plots

Output: `phase2_eda.csv`

## Phase 3: Feature Engineering

In this phase, I extracted my five assigned stylometric features:

1. **Total Characters:** Number of characters in each text.
2. **Average Syllables per Word:** Estimated average number of syllables per word.
3. **Number of Adjectives:** Number of adjectives in each text.
4. **Number of Singular Words:** Number of singular words in each text.
5. **Entity Density:** Number of named entities divided by the number of tokens.

Python and CAMeL Tools were used to extract these features.

The final dataset contains:

- 41,940 rows
- 9 columns
- 5 extracted features
- No missing values

Output: `phase3_features.csv`

## Phase 4: Model Building, Training and Evaluation

### Data Splitting

Before training, 61 rows containing identical texts with different labels were removed.

Related texts were grouped to avoid data leakage between the training, validation, and testing sets.

The final dataset was divided into approximately 70%, 15%, and 15%.

| Dataset | Number of Texts |
|---|---:|
| Training | 29,315 |
| Validation | 6,397 |
| Testing | 6,167 |
| Total | 41,879 |

There were no identical texts shared between the three sets.

### Machine Learning Models

Three machine learning models were trained using the five extracted features:

- Logistic Regression (Baseline)
- Random Forest
- Support Vector Machine (SVM)

StandardScaler was used for Logistic Regression and SVM and was fitted on the training data only.

Different hyperparameters and class weights were tested using the validation set. Macro F1-score was used to select the best model configurations because the dataset is imbalanced.

### Deep Learning Model

AraBERT was used to extract text embeddings.

Pretrained model: `aubmindlab/bert-base-arabertv02`

Each text was represented by 768 values using the CLS token.

The embeddings were extracted using Google Colab with GPU support. A Multi-Layer Perceptron (MLP) was then trained using these embeddings in JupyterLab.

Two MLP configurations were tested using the validation set.

### Final Results

All four final models were evaluated using the test set.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6167 | 0.5719 | 0.6100 | 0.5528 | 0.6517 |
| Random Forest | 0.7936 | 0.6350 | 0.5560 | 0.5590 | 0.7270 |
| SVM | 0.6112 | 0.6020 | 0.6597 | 0.5680 | 0.7311 |
| BERT + MLP | 0.9861 | 0.9825 | 0.9736 | 0.9779 | 0.9989 |

Precision, Recall, and F1-score were calculated using macro averaging.

BERT + MLP achieved the best overall results, with an accuracy of 98.61%.

SVM achieved the highest Macro F1-score among the traditional machine learning models.

Confusion matrices were created for all four models.

### Error Analysis

The BERT + MLP model incorrectly classified 86 texts:

- 58 Human texts classified as AI.
- 28 AI texts classified as Human.

Some human texts use formal academic language similar to AI-generated texts, which may explain some errors.

These results are based on the dataset used in this project.

### Saved Models

The trained models and scaler are saved in the `models` folder:

- `logistic_regression.pkl`
- `random_forest_compressed.pkl`
- `svm.pkl`
- `bert_mlp_model.pkl`
- `scaler.pkl`

The Random Forest model was compressed to reduce its file size.
The compressed model was tested and produced the same predictions
as the original model.

## Phase 5: Analysis, Interpretation and Final Reporting

### Feature Importance

Permutation Importance was used to analyze the five
features using the SVM model and validation data.

| Feature | Importance |
|---|---:|
| Total Characters | 0.225162 |
| Singular Words | 0.192600 |
| Adjectives | 0.041735 |
| Average Syllables per Word | 0.030299 |
| Entity Density | 0.000112 |

Total characters and singular words were the most
important features for the SVM model.

The results and visualization were saved in the
reports folder.

## Tools and Libraries

- Python
- JupyterLab
- Google Colab
- GitHub
- Pandas and NumPy
- Matplotlib and WordCloud
- Scikit-learn
- CAMeL Tools
- NetworkX
- PyTorch and Transformers
- Joblib

## Dataset Availability

The processed datasets and BERT embeddings are stored locally in the `data/processed` folder. They were not uploaded to GitHub because some files exceed the 25 MB website upload limit.

The notebooks and Python source files are available in this repository. The original dataset is available on Hugging Face.

## How to Run

1. Run the Phase 1 notebook to prepare the dataset.
2. Run the Phase 2 notebook for EDA.
3. Run the Phase 3 notebook to extract the features.
4. Run the data splitting section in the Phase 4 modeling notebook and save the CSV files. Skip the saved-file comparison on the first run.
5. Upload the training, validation, and testing CSV files to Google Colab.
6. Run the BERT notebook using a GPU.
7. Download the embedding files and save them in `data/processed`.
8. Complete the Phase 4 modeling notebook in JupyterLab.

## Repository Structure


```
AI-Generated-Arabic-Text-Detection/
│
├── data/
│   ├── raw/
│   │   ├── by_polishing.csv
│   │   ├── from_title.csv
│   │   └── from_title_and_content.csv
│   │
│   ├── processed/
│   │   ├── phase1_dataset.csv
│   │   ├── phase2_eda.csv
│   │   ├── phase3_features.csv
│   │   ├── phase4_train.csv
│   │   ├── phase4_val.csv
│   │   ├── phase4_test.csv
│   │   ├── X_train_bert.npy
│   │   ├── X_val_bert.npy
│   │   └── X_test_bert.npy
│   │
│   └── external/
│
├── notebooks/
│   ├── Phase1_Data_Preparation.ipynb
│   ├── Phase_2_Preprocessing_and_EDA.ipynb
│   ├── Phase3_Feature_Engineering.ipynb
│   ├── Phase4_Modeling_and_Evaluation.ipynb
│   ├── Phase4_BERT_Deep_Learning.ipynb
│   └── Phase5_Analysis_and_Interpretation.ipynb
│
├── src/
│   ├── data_preparation.py
│   ├── visualization.py
│   ├── modeling.py
│   └── utils.py
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest_compressed.pkl
│   ├── svm.pkl
│   ├── bert_mlp_model.pkl
│   └── scaler.pkl
│
├── reports/
│   ├── feature_importance.csv
│   ├── figures/
│   │   └── feature_importance.png
│   └── presentations/
│
├── requirements.txt
├── environment.yml
├── .gitignore
└── README.md
```

Note: The raw and processed datasets and BERT embeddings
are stored locally and are not included in the GitHub repository.
