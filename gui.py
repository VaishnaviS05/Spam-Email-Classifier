import tkinter as tk
from tkinter import messagebox
import pickle
from preprocess import clean_text

# Load model and vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Function to check spam
def check_spam():
    msg = text_box.get("1.0", tk.END).strip()
    
    if msg == "":
        messagebox.showwarning("Warning", "Please enter a message")
        return
    
    cleaned = clean_text(msg)
    vector = vectorizer.transform([cleaned])
    
    result = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]

    if result == 1:
        output_label.config(
            text=f"❌ Spam\nConfidence: {prob[1]*100:.2f}%",
            fg="red"
        )
    else:
        output_label.config(
            text=f"✅ Not Spam\nConfidence: {prob[0]*100:.2f}%",
            fg="green"
        )

# Function to clear text
def clear_text():
    text_box.delete("1.0", tk.END)
    output_label.config(text="")

# Create window
root = tk.Tk()
root.title("Spam Email Classifier")
root.geometry("500x400")

# Title
title = tk.Label(root, text="📧 Spam Email Classifier", font=("Arial", 16))
title.pack(pady=10)

# Text box
text_box = tk.Text(root, height=8, width=50)
text_box.pack(pady=10)

# Buttons
btn_frame = tk.Frame(root)
btn_frame.pack()

check_btn = tk.Button(btn_frame, text="Check Spam", command=check_spam)
check_btn.grid(row=0, column=0, padx=10)

clear_btn = tk.Button(btn_frame, text="Clear", command=clear_text)
clear_btn.grid(row=0, column=1, padx=10)

# Output label
output_label = tk.Label(root, text="", font=("Arial", 14))
output_label.pack(pady=20)

# Run app
root.mainloop()