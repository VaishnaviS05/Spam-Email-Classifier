import pickle
from preprocess import clean_text

# Load model
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

print("📧 Spam Email Classifier Started!")
print("Type 'exit' to quit\n")

while True:
    msg = input("Enter message: ")

    if msg.lower() == "exit":
        print("👋 Exiting program...")
        break
    
    cleaned = clean_text(msg)
    vector = vectorizer.transform([cleaned])
    
    result = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]   # 👈 confidence

    if result == 1:
        print(f"❌ Spam (Confidence: {prob[1]*100:.2f}%)\n")
    else:
        print(f"✅ Not Spam (Confidence: {prob[0]*100:.2f}%)\n")