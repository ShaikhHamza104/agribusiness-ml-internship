# Week 3 Task: Data Modelling

## Role & Context
Continuing as a **Machine Learning Data Analyst Intern**, your focus for Week 3 is building, validating, and evaluating a **Machine Learning model** using the cleaned and explored agribusiness dataset from Weeks 1 and 2.

---

## Step-by-Step Instructions

### 1. Problem Framing & Data Splitting
* Determine the appropriate machine learning paradigm based on the structure and target variable of your dataset:
  * **Regression** (e.g., predicting continuous crop yields or commodity prices)
  * **Classification** (e.g., predicting crop suitability, disease presence, or yield tiers)
  * **Clustering** (e.g., segmenting farms, regions, or soil profiles without a target label)
* Split the preprocessed dataset into **training and testing sets** (e.g., an 80/20 or 70/30 split, using stratification if performing classification) to ensure unbiased model validation.

### 2. Algorithm Selection & Assumptions
* Select a suitable machine learning algorithm tailored to your problem type and dataset characteristics.
* Document your rationale clearly:
  * **Why this algorithm:** Explain why the chosen model fits the data size, feature relationships, and task complexity (and compare against baseline alternatives if helpful).
  * **Model Assumptions:** Explicitly state the underlying mathematical or statistical assumptions of the chosen algorithm (e.g., linearity, independence of features, homoscedasticity, distance metrics) and how your dataset satisfies or accounts for them.

### 3. Model Training & Performance Evaluation
* Train the model on the training set and generate predictions on the unseen test set.
* Evaluate model quality using standard, task-appropriate metrics:
  * **Regression:** $R^2$, RMSE, MAE
  * **Classification:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
  * **Clustering:** Silhouette Score, Davies-Bouldin Index, Inertia / Elbow analysis

### 4. Documentation
* Provide clean, commented **code snippets** covering data splitting, model initialization, training, and evaluation.
* Write a clear, step-by-step explanation of your modeling pipeline and interpret the evaluation metrics in the context of the agribusiness problem.

---

## Final Deliverable
* **Format:** A single **DOC file** (`.doc` / `.docx`) containing:
  1. **Code snippets** of your machine learning implementation.
  2. **Clear explanation of your process**, including task selection, train/test split strategy, algorithm justification, and model assumptions.
  3. **Model performance evaluation** with metrics, validation results, and interpretation.

---

## Evaluation Criteria
Your submission will be assessed on:
1. **Appropriateness of Chosen Algorithm:** Alignment between the dataset, task type, stated assumptions, and selected model.
2. **Quality of the Model:** Proper train/test validation methodology, sound implementation, and strong predictive or clustering performance.
3. **Clarity of Explanations:** Clear, well-structured walkthrough of code, modeling choices, assumptions, and metric interpretations.