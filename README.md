# 🧠 Emotion-Aware Mental Health Chatbot

An AI-powered mental health support chatbot that detects user emotions and responds with empathy.

## What it does
- Classifies user emotions in real-time using DistilRoBERTa
- Retrieves relevant mental health knowledge using FAISS vector search
- Generates empathetic, context-aware responses using Claude
- Maintains multi-turn conversation history
- Displays detected emotions and knowledge sources transparently

## Architecture
User Message
↓
DistilRoBERTa → Emotion Classification
↓
FAISS + MiniLM → Knowledge Retrieval
↓
Claude → Empathetic Response Generation
↓
Streamlit Chat Interface

## Tech Stack
- **HuggingFace Transformers** — DistilRoBERTa emotion classifier
- **FAISS + Sentence Transformers** — vector knowledge retrieval
- **Anthropic Claude API** — response generation
- **Streamlit** — chat interface

## Setup
```bash
pip install torch transformers datasets scikit-learn anthropic faiss-cpu streamlit python-dotenv sentence-transformers
```
Create `.env`:
ANTHROPIC_API_KEY=your_key

Run:
```bash
streamlit run app/main.py
```