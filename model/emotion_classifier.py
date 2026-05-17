from transformers import pipeline
import torch

# Load pretrained emotion classifier from HuggingFace
# This is a DistilRoBERTa model fine-tuned on emotion datasets
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None,
    device=0 if torch.cuda.is_available() else -1
)

EMOTION_LABELS = {
    "joy": "😊",
    "sadness": "😢", 
    "anger": "😠",
    "fear": "😨",
    "disgust": "🤢",
    "surprise": "😮",
    "neutral": "😐"
}

def classify_emotion(text: str) -> dict:
    """Classify the emotion in a given text."""
    results = emotion_classifier(text)[0]
    
    # Sort by score
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    
    top_emotion = results[0]["label"].lower()
    top_score = results[0]["score"]
    
    # Get all emotions with scores above 5%
    significant_emotions = [
        {
            "emotion": r["label"].lower(),
            "score": round(r["score"], 3),
            "emoji": EMOTION_LABELS.get(r["label"].lower(), "")
        }
        for r in results if r["score"] > 0.05
    ]
    
    return {
        "top_emotion": top_emotion,
        "confidence": round(top_score, 3),
        "emoji": EMOTION_LABELS.get(top_emotion, ""),
        "all_emotions": significant_emotions
    }