from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Mental health knowledge base
KNOWLEDGE = [
    "Deep breathing exercises can help reduce anxiety. Try inhaling for 4 counts, holding for 4, and exhaling for 4.",
    "When feeling sad, it helps to reach out to a trusted friend or family member for support.",
    "Anger can be managed through physical exercise, journaling, or taking a short walk to cool down.",
    "Fear and anxiety are natural responses. Grounding techniques like the 5-4-3-2-1 method can help you feel present.",
    "Feeling overwhelmed is common. Try breaking tasks into smaller steps and focusing on one thing at a time.",
    "Sleep hygiene is crucial for mental health. Aim for 7-9 hours and maintain a consistent sleep schedule.",
    "Mindfulness meditation for even 5-10 minutes daily can significantly reduce stress and anxiety.",
    "Journaling your thoughts and feelings can help process emotions and gain clarity.",
    "Regular physical exercise releases endorphins which naturally improve mood and reduce stress.",
    "If you're experiencing persistent sadness or hopelessness, speaking with a mental health professional is important.",
    "Social connection is vital for mental wellbeing. Even small interactions can boost mood significantly.",
    "Practicing gratitude by listing 3 things you're grateful for daily can shift perspective positively.",
    "When anxious, remind yourself that feelings are temporary and this moment will pass.",
    "Self-compassion is important — treat yourself with the same kindness you would offer a good friend.",
    "Setting healthy boundaries in relationships is essential for protecting your mental and emotional energy.",
    "Cognitive reframing helps challenge negative thought patterns by looking for alternative perspectives.",
    "Nature walks and spending time outdoors have proven benefits for reducing stress and improving mood.",
    "Creative outlets like art, music, or writing can be powerful tools for emotional expression and healing.",
    "Progressive muscle relaxation — tensing and releasing muscle groups — can reduce physical tension from stress.",
    "If you feel like harming yourself, please contact a crisis helpline immediately. You are not alone."
]

class MentalHealthRAG:
    def __init__(self):
        print("Loading sentence transformer model...")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.knowledge = KNOWLEDGE
        self._build_index()

    def _build_index(self):
        """Build FAISS index from knowledge base."""
        embeddings = self.encoder.encode(self.knowledge, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype(np.float32))
        print(f"Knowledge base ready: {len(self.knowledge)} entries indexed.")

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """Retrieve most relevant knowledge for a given query."""
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_embedding.astype(np.float32), top_k)
        return [self.knowledge[i] for i in indices[0]]