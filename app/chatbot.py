import anthropic
import os
from dotenv import load_dotenv
from model.emotion_classifier import classify_emotion
from rag.knowledge_base import MentalHealthRAG

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

class EmotionAwareChatbot:
    def __init__(self):
        print("Initializing chatbot...")
        self.rag = MentalHealthRAG()
        self.conversation_history = []

    def respond(self, user_message: str) -> dict:
        """Generate an emotion-aware response to a user message."""

        # Step 1: Classify emotion
        emotion_data = classify_emotion(user_message)

        # Step 2: Retrieve relevant knowledge
        knowledge = self.rag.retrieve(user_message, top_k=3)
        knowledge_text = "\n".join([f"- {k}" for k in knowledge])

        # Step 3: Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })

        # Step 4: Generate response with Claude
        system_prompt = f"""You are a compassionate mental health support chatbot. 
You have detected that the user is feeling: {emotion_data['top_emotion']} (confidence: {emotion_data['confidence']})

Relevant mental health knowledge to draw from:
{knowledge_text}

Guidelines:
- Be warm, empathetic, and non-judgmental
- Acknowledge the user's emotion explicitly
- Offer practical, evidence-based suggestions from the knowledge provided
- Keep responses concise (3-5 sentences)
- Never diagnose or replace professional help
- If the user seems in crisis, always recommend professional resources
- Use the conversation history to maintain context"""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=500,
            system=system_prompt,
            messages=self.conversation_history
        )

        assistant_message = response.content[0].text

        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": assistant_message
        })

        return {
            "response": assistant_message,
            "emotion": emotion_data,
            "knowledge_used": knowledge
        }

    def reset(self):
        """Reset conversation history."""
        self.conversation_history = []