import logging
import numpy as np
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class EmbeddingsManager:
    """
    Manages embedding generation. Attempts to use local sentence-transformers,
    with fallbacks to Gemini embeddings or a TF-IDF-based dummy vector representation.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
        self._load_local_model()

    def _load_local_model(self):
        try:
            logger.info(f"Attempting to load local embedding model: {self.model_name}")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            logger.info("Local embedding model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load local embedding model: {e}. Fallbacks will be used.")
            self.model = None

    def get_embedding(self, text: str, api_key: str = None) -> np.ndarray:
        """
        Generates embedding vector for a given text.
        """
        if not text or not isinstance(text, str):
            return np.zeros(self.embedding_dim, dtype=np.float32)

        # 1. Try local SentenceTransformer model
        if self.model is not None:
            try:
                embedding = self.model.encode(text, convert_to_numpy=True)
                return embedding.astype(np.float32)
            except Exception as e:
                logger.error(f"Error generating embedding with local model: {e}")

        # 2. Try Gemini embedding API if key is available
        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                # Gemini embedding model
                result = genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                embedding = np.array(result['embedding'], dtype=np.float32)
                # Adjust dimensions or use as-is (Gemini embedding is 768-dim)
                self.embedding_dim = len(embedding)
                return embedding
            except Exception as e:
                logger.error(f"Error generating embedding via Gemini API: {e}")

        # 3. Last fallback: Basic hashing / bag of words embedding
        return self._generate_fallback_embedding(text)

    def get_embeddings(self, texts: list[str], api_key: str = None) -> np.ndarray:
        """
        Generates embeddings for a list of texts.
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        # 1. Try local SentenceTransformer model
        if self.model is not None:
            try:
                embeddings = self.model.encode(texts, convert_to_numpy=True)
                return embeddings.astype(np.float32)
            except Exception as e:
                logger.error(f"Error generating batch embeddings with local model: {e}")

        # 2. Sequential fallback if local fails
        results = []
        for text in texts:
            results.append(self.get_embedding(text, api_key=api_key))
        return np.array(results, dtype=np.float32)

    def _generate_fallback_embedding(self, text: str) -> np.ndarray:
        """
        Generates a basic deterministic feature vector using hash values of words.
        Ensures the system still functions if offline and model download failed.
        """
        words = text.lower().split()
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        if not words:
            return vector

        for word in words:
            # Deterministic hash to map word to index
            idx = abs(hash(word)) % self.embedding_dim
            vector[idx] += 1.0

        # Normalize the vector
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector

if __name__ == "__main__":
    # Test execution
    manager = EmbeddingsManager()
    test_text = "This is a software engineer resume highlighting python development."
    emb = manager.get_embedding(test_text)
    print(f"Generated embedding of shape: {emb.shape}")
