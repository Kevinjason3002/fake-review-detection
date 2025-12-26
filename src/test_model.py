import torch
from transformers import BertTokenizer, BertForSequenceClassification

# ✅ Load trained model
MODEL_PATH = "../model"
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict_review(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits, dim=1).item()

    return "FAKE REVIEW" if prediction == 1 else "REAL REVIEW"


# ✅ Manual Testing
if __name__ == "__main__":
    while True:
        text = input("Enter a review: ")

        if text.lower() == "exit":
            break

        print("Prediction:", predict_review(text))
