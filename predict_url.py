import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Ask for URL input
input_url = input("Enter a URL to check if it's phishing or legitimate: ")

# Preprocess and predict
input_data = vectorizer.transform([input_url])
prediction = model.predict(input_data)

print("🕵️‍♂️ This URL is:", prediction[0])
