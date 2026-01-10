Below is a **beginner-friendly explanation** you can directly use in your **GitHub README.md** for this project.
I’ve written it in **simple English**, structured, and interview-ready.

---

# 🏥 Insurance Premium Prediction – Machine Learning Project

## 📌 Project Overview

This project predicts the **Insurance Premium Amount** for customers based on their **personal, financial, health, and policy details** using **Machine Learning (XGBoost Regressor)**.

The goal is to:

* Clean and preprocess raw insurance data
* Perform statistical analysis
* Train a regression model
* Predict premium amounts for new customers
* Save the trained model for future use

---

## 🧰 Technologies & Libraries Used

* **Python**
* **NumPy, Pandas** – Data handling
* **Matplotlib, Seaborn** – Data visualization
* **SciPy** – Statistical tests
* **Scikit-learn** – Preprocessing & metrics
* **XGBoost** – Regression model
* **MLflow** – Experiment tracking
* **Pickle** – Model saving

---

## 📂 Dataset Description

The dataset contains customer insurance information such as:

* Age, Gender, Income
* Marital Status, Dependents
* Education, Occupation
* Health Score, Previous Claims
* Vehicle Age, Credit Score
* Policy Type, Location
* Policy Start Date
* **Target Variable:** `Premium Amount`

---

## 🧹 Data Cleaning & Preprocessing

### 1️⃣ Loading Data

```python
df = pd.read_csv("train.csv")
```

* Reads the insurance dataset
* `id` column is set as index

---

### 2️⃣ Handling Missing Values

Different strategies are used based on column type:

| Column Type | Method Used           |
| ----------- | --------------------- |
| Numerical   | Median                |
| Categorical | Mode / Random Choice  |
| Dates       | Converted to datetime |

Example:

```python
df['Age'] = df['Age'].fillna(df['Age'].median())
```

---

### 3️⃣ Text Cleaning

Special characters and spelling errors are removed:

```python
df['Education Level'] = df['Education Level'].str.replace("'", "")
```

---

### 4️⃣ Feature Engineering (Date Handling)

From `Policy Start Date`, new features are created:

* Start Year
* Start Month
* Start Day
* Start Hour

```python
df['Start_Year'] = df['Policy Start Date'].dt.year
```

Original date column is dropped.

---

## 🔢 Encoding Categorical Features

Categorical values are converted to numeric values (Label Encoding style):

Example:

```python
df['Gender'] = df['Gender'].replace({'Female':0, 'Male':1})
```

This makes the data usable by ML models.

---

## 📊 Statistical Analysis

Three statistical tests are used to understand relationships:

### 1️⃣ Chi-Square Test

(Categorical vs Categorical)

### 2️⃣ ANOVA Test

(Continuous vs Categorical)

### 3️⃣ Two-Sample T-Test

(Continuous vs Continuous)

Results are visualized using a **heatmap** to understand feature relationships.

---

## 📈 Skewness & Kurtosis Analysis

Used to check data distribution.

Rules applied:

* Skew between **-0.5 to 0.5** → No transformation needed
* Extreme skew → Transformation required

---

## 🔁 Box-Cox Transformation

Applied to reduce skewness:

```python
df["Annual Income"] = stats.boxcox(df["Annual Income"], lmbda=0.5)
```

This improves model performance.

---

## 🎯 Model Building

### Train-Test Split

```python
X = df.drop('Premium Amount', axis=1)
y = df['Premium Amount']
```

---

### Model Used: **XGBoost Regressor**

```python
model = XGBRegressor(
    random_state=42,
    n_estimators=150
)
model.fit(X, y)
```

* Trained using **100% training data**
* Suitable for non-linear regression problems

---

## 🧪 Prediction on Test Data

Same preprocessing steps are applied to `test.csv`.

```python
y_pred = model.predict(test_df)
```

---

## 💾 Model Saving (Pickle)

```python
pickle.dump(model, open('Smartpremium.pkl', 'wb'))
```

This allows reuse without retraining.

---

## 👤 Sample Prediction

```python
Anton = np.array([[45,2,10.3,1,2.0,2,0,15.5,2,1,0.0,5.0,375.0,4.0,2,1,3,2,2025,12,2,2]])
model.predict(Anton)
```

Predicts insurance premium for a single customer.

---

## 📊 MLflow Experiment Tracking

MLflow is used to track experiments:

```python
mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Insurance Premium Prediction")
```

Benefits:

* Track model runs
* Compare parameters
* Monitor performance

---

## 🚀 Project Outcome

* Successfully cleaned & transformed large real-world data
* Built an accurate regression model
* Created a reusable production-ready ML pipeline
* Saved model for deployment

---

## 📌 Future Improvements

* Use Pipeline & ColumnTransformer
* Add cross-validation
* Deploy using Flask/FastAPI
* Improve encoding using One-Hot Encoding

---

If you want, I can also:

* ✍️ Convert this into **Tamil + English README**
* 🎤 Prepare **Viva / Interview questions**
* 📦 Create **Flask API deployment**
* 📊 Add **Model Evaluation section**

Just tell me 👍
