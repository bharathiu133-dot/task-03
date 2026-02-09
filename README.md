import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset (IMPORTANT FIX)
df = pd.read_csv("bank.csv")

# 2. Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# 3. Features & Target
target = 'deposit'
X = df.drop(target, axis=1)
y = df[target]

# 4. Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 5. Train Decision Tree
dtc = DecisionTreeClassifier(max_depth=5, random_state=42)
dtc.fit(X_train, y_train)

# 6. Evaluation
y_pred = dtc.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# 7. Tree visualization
plt.figure(figsize=(22,12))
plot_tree(dtc, feature_names=X.columns,
          class_names=['No','Yes'], filled=True)
plt.show()

# 8. Rules
print(export_text(dtc, feature_names=list(X.columns)))

