import os
import sys
import uuid
import logging

# Ensure imports work seamlessly
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

from parser import ResumeParser
from embeddings import EmbeddingsManager
from ats_score import ATSScorer
from rag_pipeline import RAGPipeline
import utils

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_pre_screen():
    logger.info("Starting initial sample resumes screening...")
    
    # 1. Initialize pipelines
    embeds = EmbeddingsManager()
    parser = ResumeParser()
    scorer = ATSScorer(embeddings_manager=embeds)
    rag = RAGPipeline(db_path=os.path.join(script_dir, "vector_db"), embeddings_manager=embeds)
    
    # Initialize DB
    utils.init_db(os.path.join(script_dir, "candidates_history.db"))
    
    # 2. Paths
    resumes_dir = os.path.join(script_dir, "resumes")
    jds_dir = os.path.join(script_dir, "job_descriptions")
    
    jd_file_path = os.path.join(jds_dir, "python_developer_jd.pdf")
    
    if not os.path.exists(jd_file_path):
        logger.error(f"Job Description file not found at {jd_file_path}. Please run generate_samples.py first.")
        return
        
    # Extract JD text
    logger.info("Extracting Job Description text...")
    jd_text = parser.extract_text(jd_file_path)
    jd_profile = parser.parse_locally(jd_text)
    
    # 3. Process Sample Resumes
    resumes = ["alice_smith_resume.pdf", "bob_jones_resume.pdf", "charlie_brown_resume.pdf"]
    
    for filename in resumes:
        resume_path = os.path.join(resumes_dir, filename)
        if not os.path.exists(resume_path):
            logger.warning(f"Resume file not found: {resume_path}")
            continue
            
        logger.info(f"Processing candidate: {filename}")
        candidate_id = f"cand_{filename.split('_')[0]}"  # e.g. cand_alice, cand_bob
        
        # Parse Resume text
        raw_text = parser.extract_text(resume_path)
        profile = parser.parse_locally(raw_text)
        profile["candidate_id"] = candidate_id
        
        # Save to SQLite candidate history
        utils.save_candidate_profile(candidate_id, profile, raw_text, filename)
        
        # Add to FAISS Vector database
        rag.add_candidate(candidate_id, profile.get("name"), raw_text)
        
        # Run ATS score matching
        scores = scorer.calculate_scores(profile, jd_profile, raw_text, jd_text)
        
        # Generate and save report PDF
        pdf_path = utils.generate_pdf_report(
            profile, 
            "Python Backend Engineer", 
            scores, 
            output_dir=os.path.join(script_dir, "outputs")
        )
        
        # Log run in DB
        utils.save_ats_run(candidate_id, "Python Backend Engineer", scores, pdf_path)
        logger.info(f"Completed screening for {profile.get('name')}. Score: {scores['overall_score']}%")
        
    # Save Vector DB index
    rag.save_index()
    logger.info("Initial screening complete! All data stored in SQLite database and FAISS index.")

if __name__ == "__main__":
    run_pre_screen()
