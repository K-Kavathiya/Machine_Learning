# AICS Exam Playbook: Copy-Paste Templates & Model-Switching Guide

Upload this file to GitHub. When viewed on GitHub, every code block has a **Copy** button in the top-right corner.

---

## 1. Quick Decision Guide: Which Template Do I Use?

| If the exam question gives you... | Use |
| :--- | :--- |
| **CSV / Tabular data** with Classical ML (Random Forest, SVM, Logistic Regression, Decision Tree, k-NN, Naive Bayes, Gradient Boosting, Regression) | **Template 1** |
| **CSV / Tabular data** and asks to **`build, compile, fit, evaluate, predict`** with a Neural Network (Keras MLP) | **Template 2** |
| **Images / 2D Byte Grids** (e.g. malware images, digits) with Keras CNN | **Template 3** |
| **Ordered Sequences** (e.g. login event IDs, API calls, time steps) with Keras RNN / LSTM | **Template 4** |
| **Raw Text / SMS / Emails / Threat Reports** (classification, clustering, IOC regex extraction) | **Template 5** |
| **Computer Vision** (HOG + SVM, Eigenfaces PCA + SVM, IoU, NMS) | **Template 6** |
| **No Labels / Anomaly Detection** (K-Means, DBSCAN, Agglomerative, Isolation Forest) | **Template 7** |

---

## 2. What EXACTLY to Change When Switching Models

### A. Switching Classical ML Models (Template 1)
When swapping one scikit-learn model for another inside `Pipeline([("prep", prep), ("model", model)])`:

1. **Swap the `model = ...` line:**
   * `LogisticRegression(max_iter=2000)` *(fast linear baseline; add `class_weight="balanced"` for imbalanced data)*
   * `KNeighborsClassifier(n_neighbors=5)`
   * `DecisionTreeClassifier(random_state=42)` *(add `max_depth=5` or `ccp_alpha=1e-4` to prune/prevent overfitting)*
   * `GaussianNB()`
   * `SVC(kernel="rbf", C=1.0, gamma="scale")` *(Note: `SVC` does NOT have `predict_proba` unless you add `probability=True`; use `decision_function` or `predict`)*
   * `RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)` *(best default for tabular security data)*
   * `AdaBoostClassifier(n_estimators=200, random_state=42)`
   * `GradientBoostingClassifier(random_state=42)` or `HistGradientBoostingClassifier(random_state=42)`
2. **If switching from Classification to Regression (predicting a continuous number):**
   * Swap `model` to `LinearRegression()`, `Ridge(alpha=10)`, or `Lasso(alpha=0.01, max_iter=10000)`.
   * **Remove** `stratify=y` and `stratify=y_temp` from `train_test_split(...)`.
   * **Replace** `classification_report` / `confusion_matrix` with `mean_absolute_error`, `mean_squared_error`, `r2_score`.
3. **If using `GridSearchCV` / `RandomizedSearchCV` with a Pipeline:**
   * Every parameter name in `param_grid` MUST start with `model__` (double underscore), e.g. `{"model__max_depth": [None, 10, 20]}` for trees, or `{"model__C": [0.1, 1, 10]}` for LR/SVM.

---

### B. Switching Keras Deep Learning Models (Templates 2, 3, 4)

#### 1. What changes between MLP, CNN, and RNN/LSTM?
Only the **input shape** and the **hidden layers** change; `compile`, `fit`, `evaluate`, and `predict` stay the same!

| Architecture | Expected `X_train.shape` | `keras.Input(shape=...)` | Core Hidden Layers |
| :--- | :--- | :--- | :--- |
| **MLP (Tabular)** | `(N, num_features)` | `keras.Input(shape=(X_train.shape[1],))` | `layers.Dense(64, activation="relu")` |
| **CNN (Images)** | `(N, H, W, C)` *(if 3D `(N, H, W)`, add `[..., None]`)* | `keras.Input(shape=(H, W, C))` | `layers.Conv2D(...)` -> `layers.MaxPooling2D(2)` -> `layers.Flatten()` |
| **RNN / LSTM (Event IDs)** | `(N, seq_len)` | `keras.Input(shape=(T,))` | `layers.Embedding(input_dim=VOCAB, output_dim=8)` -> `layers.LSTM(16)` |
| **RNN / LSTM (Numeric 3D)** | `(N, seq_len, n_feats)` | `keras.Input(shape=(T, n_feats))` | **NO Embedding!** Directly `layers.LSTM(16)` |

* **Switching `SimpleRNN` $\leftrightarrow$ `LSTM`:** Replace `layers.SimpleRNN(16)` with `layers.LSTM(16)` (nothing else changes).

#### 2. What changes when the Output Task changes? (The `compile()` Lookup Table)
Whenever you switch between **Binary**, **Multi-class**, or **Regression**, you MUST update **all three** of these together:

| Task Type | 1. Last `Dense` Layer | 2. `loss=` in `model.compile()` | 3. Converting `model.predict(X_test)` to `y_pred` |
| :--- | :--- | :--- | :--- |
| **Binary** (`0` or `1`) | `layers.Dense(1, activation="sigmoid")` | `"binary_crossentropy"` | `y_pred = (model.predict(X_test).ravel() >= 0.5).astype(int)` |
| **Multi-class (Integer labels `0, 1, 2...`)** | `layers.Dense(K, activation="softmax")` | `"sparse_categorical_crossentropy"` | `y_pred = model.predict(X_test).argmax(axis=1)` |
| **Multi-class (One-hot labels `[0,1,0]`)** | `layers.Dense(K, activation="softmax")` | `"categorical_crossentropy"` | `y_pred = model.predict(X_test).argmax(axis=1)` |
| **Regression (Continuous number)** | `layers.Dense(1)` *(no activation)* | `"mse"` | `y_pred = model.predict(X_test).ravel()` |

---

### C. Switching NLP Classifiers & Vectorizers (Template 5)
* **Switching Classifier:**
  * `LogisticRegression(max_iter=2000, class_weight="balanced")` *(has `predict_proba`)*
  * `MultinomialNB()` *(has `predict_proba`)*
  * `LinearSVC(class_weight="balanced")` *(NO `predict_proba` — use `predict()` or `decision_function()`)*
* **Switching Word Features $\leftrightarrow$ Character n-grams (for misspelled/evasion spam):**
  * Standard words: `TfidfVectorizer(ngram_range=(1, 2), min_df=2)`
  * Evasion-resistant chars: `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)`

---

## 3. Copy-Paste Exam Templates

### Template 1: Classical ML Pipeline (Unit 2 — Tabular CSV)
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# 1. LOAD & CLEAN
df = pd.read_csv("dataset.csv")                 # <-- CHANGE: file path
df = df.drop_duplicates().reset_index(drop=True)

# 2. TARGET & FEATURES
TARGET = "label"                                # <-- CHANGE: target column name
y = (df[TARGET] != "normal").astype(int)        # <-- CHANGE: for binary 0/1. If already 0/1 use df[TARGET]
                                                # <-- CHANGE: for multi-class text use LabelEncoder().fit_transform(df[TARGET])
X = df.drop(columns=[TARGET])                   # <-- CHANGE: add any ID/metadata columns to drop

NUM_COLS = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
CAT_COLS = X.select_dtypes(include=["object", "category"]).columns.tolist()

# 3. SPLIT (60% train / 20% val / 20% test, no leakage)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

# 4. PREPROCESSOR
num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))])
prep = ColumnTransformer([("num", num_pipe, NUM_COLS), ("cat", cat_pipe, CAT_COLS)])

# 5. BUILD & TRAIN MODEL
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)  # <-- CHANGE: swap model here
pipe = Pipeline([("prep", prep), ("model", model)])
pipe.fit(X_train, y_train)

# 6. EVALUATE & PREDICT
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
```

---

### Template 2: Keras MLP — Build, Compile, Fit, Evaluate, Predict (Unit 3)
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
from tensorflow.keras import layers

# 1. PREPARE (assume df loaded, X_all one-hot encoded, y_all numeric)
X_all = pd.get_dummies(df.drop(columns=["label"])).astype(float).values  # <-- CHANGE: target column
y_all = (df["label"] != "normal").astype(int).values                     # <-- CHANGE: target logic

X_tmp, X_test, y_tmp, y_test = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=42)

scaler = StandardScaler().fit(X_train)          # Fit on TRAIN only!
X_train, X_val, X_test = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

# 2. BUILD
n_in = X_train.shape[1]
model = keras.Sequential([
    keras.Input(shape=(n_in,)),
    layers.Dense(64, activation="relu"),        # <-- CHANGE: hidden units if asked
    layers.Dropout(0.3),                        # <-- CHANGE: dropout rate (0.2-0.5)
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid"),      # <-- CHANGE: see Compile Lookup Table (Section 2B)
])

# 3. COMPILE
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),  # <-- CHANGE: learning_rate if asked
    loss="binary_crossentropy",                            # <-- CHANGE: see Compile Lookup Table
    metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")]
)

# 4. FIT (TRAIN)
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,                                  # <-- CHANGE: epochs if asked
    batch_size=128,                             # <-- CHANGE: batch_size if asked
    callbacks=[stop],
    verbose=2
)

# 5. EVALUATE & 6. PREDICT
print("Evaluate:", model.evaluate(X_test, y_test, verbose=0, return_dict=True))
p_test = model.predict(X_test, verbose=0).ravel()
y_pred = (p_test >= 0.5).astype(int)            # <-- CHANGE: for multi-class use model.predict(X_test).argmax(axis=1)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))
```

---

### Template 3: Keras CNN — Images / Malware Byte Grids (Unit 3)
```python
from tensorflow import keras
from tensorflow.keras import layers

# Note: If X_train is 3D (N, H, W), reshape to 4D: X_train = X_train[..., None]
cnn = keras.Sequential([
    keras.Input(shape=(32, 32, 1)),             # <-- CHANGE: (height, width, channels)
    layers.Conv2D(16, 3, activation="relu"),    # <-- CHANGE: filters (16, 32) & kernel_size (3). Add padding="same" if asked
    layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dense(32, activation="relu"),
    layers.Dense(3, activation="softmax"),      # <-- CHANGE: number of classes K (or 1 + "sigmoid" for binary)
])

cnn.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",     # <-- CHANGE: "binary_crossentropy" if binary
    metrics=["accuracy"]
)
cnn.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2, verbose=2)
print("Test:", cnn.evaluate(X_test, y_test, verbose=0))
y_pred = cnn.predict(X_test, verbose=0).argmax(axis=1)  # <-- CHANGE: (pred >= 0.5).astype(int) if binary
```

---

### Template 4: Keras RNN / LSTM — Sequences (Unit 3)
```python
from tensorflow import keras
from tensorflow.keras import layers

T = 40                                          # <-- CHANGE: sequence length
VOCAB_SIZE = 10                                 # <-- CHANGE: max integer ID + 1

model = keras.Sequential([
    keras.Input(shape=(T,)),                    # <-- CHANGE: if 3D numeric (N, T, F), use shape=(T, F) and REMOVE Embedding
    layers.Embedding(input_dim=VOCAB_SIZE, output_dim=8),
    layers.LSTM(16),                            # <-- CHANGE: swap to layers.SimpleRNN(16) if asked
    layers.Dense(1, activation="sigmoid"),      # <-- CHANGE: see Compile Lookup Table
])

model.compile(
    optimizer=keras.optimizers.Adam(0.003),
    loss="binary_crossentropy",                 # <-- CHANGE: see Compile Lookup Table
    metrics=["accuracy"]
)
model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2, verbose=0)
print("Test:", model.evaluate(X_test, y_test, verbose=0))
```

---

### Template 5: NLP — Text Classification & IOC Extraction (Unit 4B)
```python
# --- A. TEXT CLASSIFICATION ---
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.25, stratify=labels, random_state=0)

clf = LogisticRegression(max_iter=2000, class_weight="balanced")  # <-- CHANGE: or MultinomialNB() / LinearSVC(class_weight="balanced")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)             # <-- CHANGE: for evasion/typos use analyzer="char_wb", ngram_range=(3, 5)

pipe = make_pipeline(vec, clf).fit(X_tr, y_tr)
pred = pipe.predict(X_te)
print(classification_report(y_te, pred))
print(confusion_matrix(y_te, pred))

# --- B. REGEX IOC EXTRACTION ---
import re
refang = report.replace("[.]", ".").replace("hxxp", "http")
patterns = {
    "ipv4":   r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "email":  r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "url":    r"\bhttps?://[^\s,]*[^\s,.]",
    "md5":    r"\b[a-fA-F0-9]{32}\b",
    "sha256": r"\b[a-fA-F0-9]{64}\b",
    "cve":    r"\bCVE-\d{4}-\d{4,7}\b",
}
iocs = {k: sorted(set(re.findall(p, refang))) for k, p in patterns.items()}
```

---

### Template 6: Computer Vision — HOG+SVM, Eigenfaces, IoU (Unit 4A)
```python
import numpy as np
from skimage import feature
from sklearn.svm import SVC
from sklearn.decomposition import PCA

# --- A. HOG + SVM ---
X_hog = np.array([feature.hog(im, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for im in imgs])
# <-- CHANGE: pixels_per_cell=(5, 5) for 25x25 images, (16, 16) for large images
svm = SVC(kernel="rbf", C=10, gamma="scale").fit(X_tr, y_tr)

# --- B. EIGENFACES (PCA + SVM) ---
pca = PCA(n_components=60, whiten=True, random_state=0).fit(X_tr)  # <-- CHANGE: n_components
E_tr, E_te = pca.transform(X_tr), pca.transform(X_te)
clf = SVC(kernel="rbf", C=10, gamma="scale").fit(E_tr, y_tr)

# --- C. IoU (boxes as (x1, y1, x2, y2)) ---
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)
```

---

### Template 7: Unsupervised & Anomaly Detection (Unit 2 Part 15)
```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

# --- A. K-MEANS ---
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X_scaled)  # <-- CHANGE: n_clusters
print("Silhouette:", silhouette_score(X_scaled, km.labels_))

# --- B. ISOLATION FOREST (Train ONLY on normal traffic!) ---
iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
iso.fit(X_train[y_train == 0])                  # Normal class == 0 only
anomaly_score = -iso.score_samples(X_test)      # Higher = more anomalous
```

---

## 4. Outlier & Missing-Value Quick Snippets (Feature Engineering)
```python
# IQR Outlier Capping
q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
iqr = q3 - q1
low, up = q1 - 1.5 * iqr, q3 + 1.5 * iqr
df[col] = df[col].clip(lower=low, upper=up)

# Missing Values Check
print(df.isnull().sum())
```
