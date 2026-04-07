import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load data
data = pd.read_csv("spam.csv", encoding='latin-1')

# 2. Keep needed columns
data = data[['v1','v2']]
data.columns = ['label','text']

# 3. Basic EDA (graph)
data['label'].value_counts().plot(kind='bar', color=['purple','orange'])
plt.title("Spam vs Ham")
plt.show()

# 4. Simple preprocessing (no complex function)
data['text'] = data['text'].str.lower()   # lowercase
data['text'] = data['text'].str.replace('[^a-zA-Z ]','', regex=True)

# 5. Split data
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# 6. Convert text → numbers
cv = CountVectorizer(stop_words='english')
X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

# 7. Train model
model = LogisticRegression()
model.fit(X_train_cv, y_train)

# 8. Predict
pred = model.predict(X_test_cv)

# 9. Evaluation
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
