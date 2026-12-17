import joblib
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Part 1: load data and handle missing values
df = sns.load_dataset("penguins")
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
df = df[features + ["species"]].dropna()
X = df[features]
y = df["species"]

# Part 2: split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Compare K values with cross-validation on training data only
# (the pipeline scales inside each fold, so there is no data leakage)
best_k = 0
best_score = 0
for k in [3, 5, 7, 9]:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    score = cross_val_score(pipe, X_train, y_train, cv=5).mean()
    print("K =", k, "CV accuracy =", round(score, 4))
    if score > best_score:
        best_k = k
        best_score = score
print("Best K:", best_k)

# Fit the scaler on the training set only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion matrix:", model.classes_)
print(confusion_matrix(y_test, y_pred))

# Part 3: save model and scaler
joblib.dump(model, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Saved knn_model.pkl and scaler.pkl")
