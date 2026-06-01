import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Any, Tuple
import faiss
from embeddings import EmbeddingsManager

logger = logging.getLogger(__name__)

class RAGPipeline:
    """
    Manages vector database storage, semantic candidate retrieval,
    and conversational RAG queries using local FAISS and Gemini API.
    """
    def __init__(self, db_path: str = "vector_db", embeddings_manager: EmbeddingsManager = None):
        self.db_path = db_path
        self.embeddings_manager = embeddings_manager or EmbeddingsManager()
        self.index = None
        self.metadata = []  # List of dicts containing {candidate_id, candidate_name, text_chunk}
        self.embedding_dim = self.embeddings_manager.embedding_dim
        
        # Ensure database directory exists
        os.makedirs(self.db_path, exist_ok=True)
        self.load_index()

    def _split_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        """
        Splits text into chunks of specified size and overlap.
        """
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
            i += (chunk_size - overlap)
        return chunks

    def add_candidate(self, candidate_id: str, candidate_name: str, raw_text: str, api_key: str = None):
        """
        Chunks candidate resume text, embeds, and indexes them in FAISS.
        """
        chunks = self._split_text(raw_text)
        if not chunks:
            return

        embeddings = self.embeddings_manager.get_embeddings(chunks, api_key=api_key)
        
        # Initialize FAISS Index if not already created
        # We use IndexFlatL2 for simplicity and small/medium candidate sizes (perfect for L2 search)
        if self.index is None:
            self.embedding_dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(self.embedding_dim)

        # Add to index
        self.index.add(embeddings)

        # Append metadata
        for chunk in chunks:
            self.metadata.append({
                "candidate_id": candidate_id,
                "candidate_name": candidate_name,
                "text_chunk": chunk
            })
            
        logger.info(f"Indexed {len(chunks)} chunks for candidate: {candidate_name}")

    def semantic_search(self, query: str, top_k: int = 5, api_key: str = None) -> List[Dict[str, Any]]:
        """
        Finds the most semantically relevant resume chunks for a given query.
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Search query executed, but the vector database is empty.")
            return []

        # Embed query
        query_emb = self.embeddings_manager.get_embedding(query, api_key=api_key)
        query_emb = np.expand_dims(query_emb, axis=0)

        # Search index
        distances, indices = self.index.search(query_emb, min(top_k, self.index.ntotal))

        # Format results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            
            meta = self.metadata[idx]
            results.append({
                "candidate_id": meta["candidate_id"],
                "candidate_name": meta["candidate_name"],
                "text_chunk": meta["text_chunk"],
                "distance": float(distances[0][i]),
                # Convert L2 distance to an approximate match confidence percentage
                "confidence": round(max(0.0, 100.0 - (distances[0][i] * 50.0)), 1)
            })

        return results

    def clear_database(self):
        """
        Resets and clears the vector database.
        """
        self.index = None
        self.metadata = []
        self.save_index()
        logger.info("Vector database cleared successfully.")

    def save_index(self):
        """
        Persists FAISS Index and metadata to disk.
        """
        index_file = os.path.join(self.db_path, "faiss_index.bin")
        meta_file = os.path.join(self.db_path, "metadata.pkl")

        if self.index is not None:
            faiss.write_index(self.index, index_file)
            with open(meta_file, "wb") as f:
                pickle.dump(self.metadata, f)
            logger.info("FAISS database persisted to disk.")
        else:
            # Delete physical files if database is empty/cleared
            if os.path.exists(index_file):
                os.remove(index_file)
            if os.path.exists(meta_file):
                os.remove(meta_file)

    def load_index(self):
        """
        Loads FAISS Index and metadata from disk.
        """
        index_file = os.path.join(self.db_path, "faiss_index.bin")
        meta_file = os.path.join(self.db_path, "metadata.pkl")

        if os.path.exists(index_file) and os.path.exists(meta_file):
            try:
                self.index = faiss.read_index(index_file)
                with open(meta_file, "rb") as f:
                    self.metadata = pickle.load(f)
                self.embedding_dim = self.index.d
                logger.info(f"Loaded existing FAISS database with {self.index.ntotal} vectors.")
            except Exception as e:
                logger.error(f"Error loading FAISS database from disk: {e}. Resetting...")
                self.index = None
                self.metadata = []

    def query_chatbot(self, user_query: str, api_key: str = None) -> str:
        """
        Queries the database for context, then prompts Gemini to answer the user's recruiter query.
        """
        if not api_key:
            return "Please provide a Gemini API Key in the sidebar to activate the AI Recruiter Chatbot."

        # 1. Retrieve semantic context (top 6 chunks)
        results = self.semantic_search(user_query, top_k=6, api_key=api_key)
        
        if not results:
            return "No candidates found in the database. Please upload resumes first."

        # Format context string
        context_str = ""
        for i, res in enumerate(results):
            context_str += f"[{i+1}] Candidate: {res['candidate_name']} (ID: {res['candidate_id']})\n"
            context_str += f"Resume Content: {res['text_chunk']}\n\n"

        # 2. Query Gemini
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("models/gemini-1.5-flash")
            
            prompt = f"""
            You are an advanced AI recruiter chatbot. Answer the recruiter's question based ONLY on the candidate resume contexts retrieved below.
            If the answer cannot be found in the context, be honest and state that you cannot find it, but offer a reasonable inference based on the candidate's profile.
            Keep your answer professional, concise, and structured (use bullet points and bold text where helpful).

            RECRUITER QUESTION:
            {user_query}

            RETRIEVED CANDIDATE CONTEXT:
            {context_str}
            """
            
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"Error querying Gemini: {e}"

if __name__ == "__main__":
    # Test stub
    db = RAGPipeline(db_path="vector_db")
    db.add_candidate("c1", "Alice Smith", "Alice is a Python Developer with 5 years experience in Django, PyTorch, Docker.")
    db.add_candidate("c2", "Bob Jones", "Bob is a Frontend Developer with React, Vue, TypeScript, CSS experience.")
    db.save_index()
    
    # Semantic search test
    hits = db.semantic_search("python django backend")
    print("Semantic Search Hits:")
    for h in hits:
        print(f"- {h['candidate_name']} (conf: {h['confidence']}%): {h['text_chunk']}")
