# DecodeLabs AI Internship - Project 2
Data Classification Using AI - Iris Dataset | DecodeLabs Project 2


## Project Name: Iris Dataset Classification using KNN
This project implements a Supervised Machine Learning model to classify Iris flower species (Setosa, Versicolor, and Virginica) based on their sepal and petal measurements.

## Dataset
* **Dataset Used:** `iris.csv`
* **Features:** Sepal Length, Sepal Width, Petal Length, Petal Width
* **Target Classes:** Iris-setosa, Iris-versicolor, Iris-virginica

## Tech Stack & Libraries Used
* **Language:** Python
* **IDE:** VS Code
* **Libraries:** * `pandas` & `numpy` (Data Manipulation)
  * `scikit-learn` (Machine Learning Model & Preprocessing)

## Model Details & Workflow
1. **Data Preprocessing:** Loaded the `iris.csv` dataset and separated features from targets.
2. **Feature Scaling:** Used `StandardScaler` to normalize the data for better performance.
3. **Model Selection:** Implemented the **K-Nearest Neighbors (KNN)** algorithm.
4. **Train-Test Split:** Split the dataset into training and testing sets to evaluate performance.
5. **Evaluation:** Checked the model accuracy and generated the confusion matrix.

## Results
* **Model Accuracy:** 100% 
* The model perfectly classifies the species based on the testing data.
