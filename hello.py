import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import joblib

# 1. Load dataset (Update the path to your own CSV location)
df = pd.read_csv(r"C:\Users\C Nixen Shiji\Downloads\URL dataset.csv")

# 2. Check column names
print(df.columns)

# 3. Rename columns if necessary
# If your column names are like "url" and "type", rename "type" to "label"
df.rename(columns={"type": "label"}, inplace=True)

# 4. Prepare data
X = df["url"]
y = df["label"]

# 5. Convert URLs to numerical features
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

# 7. Train the model
model = MultinomialNB()
model.fit(X_train, y_train)

# 8. Save the model and vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model training complete and saved.")
