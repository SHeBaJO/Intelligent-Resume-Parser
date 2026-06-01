import os
import pickle
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Sample training corpus comprising key text from different domains: Software Engineering, Data Science, Marketing, HR, Finance
TRAINING_CORPUS = [
    # Software Engineering / Backend
    "Software engineer developer python java c++ backend microservices rest api system design kubernetes docker scalability sql database git linux agile scrum",
    # Data Science / Machine Learning
    "data scientist machine learning python pytorch tensorflow scikit-learn pandas numpy statistics neural networks llm rag deep learning natural language processing computer vision tableau spark sql data analysis",
    # Frontend Development
    "frontend developer software engineer javascript typescript react next.js vue angular css tailwind html web responsive design UI UX sass webpack node.js",
    # Product / Project Management
    "product manager project manager agile scrum jira confluence roadmaps sprints release documentation backlog prioritization stakeholder management KPIs product strategy user stories",
    # Human Resources / Recruitment
    "human resources HR recruiting talent acquisition sourcing onboarding benefits compensation employee relations performance management compliance ATS Greenhouse Lever Workday interview candidate screening",
    # Finance / Business Analyst
    "financial business analyst excel forecasting accounting budgeting dashboard power bi sql data analytics reporting valuation compliance financial modeling risk management"
]

def train_tfidf_model(output_dir: str = None):
    """
    Fits a TfidfVectorizer on a representative domain corpus and saves the model.
    """
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "tfidf_vectorizer.pkl")

    logger.info("Initializing TfidfVectorizer training...")
    
    # Initialize and fit the TF-IDF vectorizer
    # We use a custom ngram_range to capture phrases (e.g. 'machine learning', 'system design')
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        lowercase=True
    )
    
    vectorizer.fit(TRAINING_CORPUS)
    
    logger.info(f"Model successfully trained with a vocabulary of {len(vectorizer.get_feature_names_out())} terms.")
    
    # Save the fitted model
    with open(model_path, "wb") as f:
        pickle.dump(vectorizer, f)
        
    logger.info(f"Saved trained TF-IDF vectorizer to: {model_path}")

class LocalMLMatcher:
    """
    Utility class to load the trained TF-IDF vectorizer and calculate matching metrics.
    """
    def __init__(self, model_dir: str = None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        self.model_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
        self.vectorizer = None
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
                logger.info("Loaded trained local TF-IDF model successfully.")
            except Exception as e:
                logger.error(f"Error loading TF-IDF model: {e}")
        else:
            logger.warning("TF-IDF model not found. Running training inline...")
            train_tfidf_model(os.path.dirname(self.model_path))
            self.load_model()

    def get_similarity(self, text_a: str, text_b: str) -> float:
        """
        Calculates the cosine similarity between two text segments using the trained vectorizer.
        """
        if self.vectorizer is None:
            logger.warning("Vectorizer not loaded. Using fallback TF-IDF vectorizer.")
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf = vectorizer.fit_transform([text_a, text_b])
            sim = cosine_similarity(tfidf[0:1], tfidf[1:2])
            return float(sim[0][0]) * 100.0

        try:
            vectors = self.vectorizer.transform([text_a, text_b])
            sim = cosine_similarity(vectors[0:1], vectors[1:2])
            return float(sim[0][0]) * 100.0
        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return 0.0

if __name__ == "__main__":
    # Train when script is run directly
    train_tfidf_model()
    
    # Verify the trained model
    matcher = LocalMLMatcher()
    resume = "Python software engineer with experience building web applications using Flask and SQL databases."
    job = "We are seeking a Backend Developer proficient in Python, SQL, and Git."
    sim_score = matcher.get_similarity(resume, job)
    print(f"Cosine Similarity score: {sim_score:.2f}%")
