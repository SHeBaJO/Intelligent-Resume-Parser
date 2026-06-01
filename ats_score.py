import re
import logging
from typing import Dict, Any, List, Set
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from embeddings import EmbeddingsManager

logger = logging.getLogger(__name__)

class ATSScorer:
    """
    Calculates ATS compatibility scores by analyzing skills,
    keywords, experience, and education matches.
    """
    def __init__(self, embeddings_manager: EmbeddingsManager = None):
        self.embeddings_manager = embeddings_manager or EmbeddingsManager()

    def calculate_scores(
        self, 
        resume_profile: Dict[str, Any], 
        jd_profile: Dict[str, Any], 
        resume_raw_text: str, 
        jd_raw_text: str,
        api_key: str = None
    ) -> Dict[str, Any]:
        """
        Calculates all sub-scores and aggregates them into the final ATS score.
        """
        # 1. Skill Match Percentage
        skill_score, skill_details = self._calculate_skill_score(
            resume_profile.get("skills", []), 
            jd_profile.get("skills", []),
            api_key
        )

        # 2. Keyword Optimization Score
        keyword_score, keyword_details = self._calculate_keyword_score(
            resume_raw_text, 
            jd_raw_text
        )

        # 3. Experience Relevance Score
        exp_score, exp_details = self._calculate_experience_score(
            resume_profile.get("experience_years", 0.0),
            jd_profile.get("experience_years", 0.0)
        )

        # 4. Education Relevance Score
        edu_score, edu_details = self._calculate_education_score(
            resume_profile.get("education", []),
            jd_profile.get("education", [])
        )

        # 5. Overall ATS Score calculation
        # Weights: Skills (40%), Experience (25%), Keywords (20%), Education (15%)
        weights = {
            "skills": 0.40,
            "experience": 0.25,
            "keywords": 0.20,
            "education": 0.15
        }
        
        overall_score = (
            (skill_score * weights["skills"]) +
            (exp_score * weights["experience"]) +
            (keyword_score * weights["keywords"]) +
            (edu_score * weights["education"])
        )

        return {
            "overall_score": round(overall_score, 1),
            "skill_match_score": round(skill_score, 1),
            "skill_details": skill_details,
            "keyword_optimization_score": round(keyword_score, 1),
            "keyword_details": keyword_details,
            "experience_relevance_score": round(exp_score, 1),
            "experience_details": exp_details,
            "education_relevance_score": round(edu_score, 1),
            "education_details": edu_details
        }

    def _calculate_skill_score(
        self, 
        resume_skills: List[str], 
        jd_skills: List[str],
        api_key: str = None
    ) -> tuple[float, Dict[str, Any]]:
        """
        Computes skill match using Jaccard Similarity and Semantic Embedding Similarity.
        """
        if not jd_skills:
            return 100.0, {"missing_skills": [], "matched_skills": list(resume_skills), "similarity": 1.0}

        # Format skills list to lower-case for direct comparison
        resume_skills_set = {s.lower() for s in resume_skills}
        jd_skills_set = {s.lower() for s in jd_skills}

        # Matched and missing skills (exact)
        matched_skills = resume_skills_set.intersection(jd_skills_set)
        missing_skills = jd_skills_set.difference(resume_skills_set)

        # Jaccard overlap: Intersection / Union
        jaccard_score = (len(matched_skills) / len(jd_skills_set)) * 100.0 if jd_skills_set else 100.0

        # Semantic embedding similarity to find synonyms/closely aligned skills
        semantic_score = 0.0
        if resume_skills and jd_skills:
            try:
                # Embed entire lists as text or embed individual words and find cross similarity
                resume_text = ", ".join(resume_skills)
                jd_text = ", ".join(jd_skills)
                
                resume_emb = self.embeddings_manager.get_embedding(resume_text, api_key=api_key)
                jd_emb = self.embeddings_manager.get_embedding(jd_text, api_key=api_key)
                
                # Compute cosine similarity
                cos_sim = float(np.dot(resume_emb, jd_emb) / (np.linalg.norm(resume_emb) * np.linalg.norm(jd_emb)))
                # Scale similarity to 0-100
                semantic_score = max(0.0, cos_sim) * 100.0
            except Exception as e:
                logger.error(f"Error calculating semantic skill similarity: {e}")
                semantic_score = jaccard_score
        else:
            semantic_score = jaccard_score

        # Combine Jaccard (40%) and Semantic (60%)
        combined_score = (jaccard_score * 0.4) + (semantic_score * 0.6)
        
        # Ensure we bound it between 0 and 100
        combined_score = min(max(combined_score, 0.0), 100.0)

        # Format details nicely
        # Retrieve the original case of skills
        matched_orig = [s for s in jd_skills if s.lower() in matched_skills]
        missing_orig = [s for s in jd_skills if s.lower() in missing_skills]

        return combined_score, {
            "matched_skills": matched_orig,
            "missing_skills": missing_orig,
            "jaccard_score": round(jaccard_score, 1),
            "semantic_score": round(semantic_score, 1)
        }

    def _calculate_keyword_score(self, resume_text: str, jd_text: str) -> tuple[float, Dict[str, Any]]:
        """
        Uses TF-IDF to find important keywords in the JD and evaluates
        their presence and density in the resume.
        """
        if not jd_text or not resume_text:
            return 0.0, {"matched_keywords": [], "missing_keywords": [], "keyword_density": 0.0}

        try:
            # Fit TF-IDF on both to extract top terms from JD
            vectorizer = TfidfVectorizer(stop_words='english', max_features=15)
            vectorizer.fit([jd_text])
            important_keywords = list(vectorizer.get_feature_names_out())
        except Exception as e:
            # Fallback regex extraction of nouns/keywords
            logger.error(f"TF-IDF failed: {e}. Falling back to simple keyword parsing.")
            important_keywords = list(set(re.findall(r'\b[a-zA-Z]{4,15}\b', jd_text.lower())))[:12]

        resume_text_lower = resume_text.lower()
        matched_keywords = []
        missing_keywords = []

        for keyword in important_keywords:
            pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
            if re.search(pattern, resume_text_lower):
                matched_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)

        # Calculate score as matched / total important keywords
        if important_keywords:
            keyword_score = (len(matched_keywords) / len(important_keywords)) * 100.0
        else:
            keyword_score = 100.0

        # Calculate keyword density (simple check of how many matched keywords appeared)
        words_count = len(resume_text_lower.split())
        density = (len(matched_keywords) / words_count * 100.0) if words_count > 0 else 0.0

        return keyword_score, {
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "keyword_density_percentage": round(density, 2)
        }

    def _calculate_experience_score(self, resume_exp: float, jd_exp: float) -> tuple[float, Dict[str, Any]]:
        """
        Evaluates years of experience relevance.
        """
        if jd_exp <= 0:
            return 100.0, {"status": "No experience requirement specified", "resume_years": resume_exp, "required_years": jd_exp}

        if resume_exp >= jd_exp:
            score = 100.0
            status = "Meets or exceeds requirement"
        else:
            # Linear penalty for lacking experience
            score = (resume_exp / jd_exp) * 100.0
            # Ensure it doesn't go below 10 (giving some credit for any experience)
            score = max(score, 10.0)
            status = f"Short of required by {round(jd_exp - resume_exp, 1)} years"

        return score, {
            "status": status,
            "resume_years": resume_exp,
            "required_years": jd_exp
        }

    def _calculate_education_score(self, resume_edu: List[Any], jd_edu: List[Any]) -> tuple[float, Dict[str, Any]]:
        """
        Evaluates education degree match based on a hierarchy.
        """
        # Parse degrees to find highest level
        degree_hierarchy = {"phd": 4, "doctorate": 4, "master": 3, "m.s": 3, "m.tech": 3, "mba": 3, "bachelor": 2, "b.s": 2, "b.tech": 2, "associate": 1, "diploma": 1}
        
        def get_highest_education_level(education_list: List[Any]) -> int:
            highest = 0
            for edu in education_list:
                edu_str = str(edu).lower()
                for degree, level in degree_hierarchy.items():
                    if degree in edu_str:
                        highest = max(highest, level)
            return highest

        resume_level = get_highest_education_level(resume_edu)
        
        # If JD education list is empty, default required level to 2 (Bachelor) or check text
        jd_level = get_highest_education_level(jd_edu)
        if jd_level == 0:
            # If no education is mentioned, give 100
            return 100.0, {"status": "No explicit degree requirements found in Job Description", "candidate_degree_level": resume_level, "required_degree_level": 0}

        if resume_level >= jd_level:
            score = 100.0
            status = "Meets or exceeds educational requirements"
        elif resume_level == 0:
            score = 40.0
            status = "No recognizable degree found on resume"
        else:
            # Difference of 1 level (e.g. Master required, Bachelor present)
            diff = jd_level - resume_level
            score = 100.0 - (diff * 25.0)
            status = "Degree below requested level"

        return score, {
            "status": status,
            "candidate_degree_level": resume_level,
            "required_degree_level": jd_level
        }

if __name__ == "__main__":
    scorer = ATSScorer()
    res_prof = {"skills": ["Python", "Machine Learning", "Git"], "experience_years": 3.0, "education": ["Bachelor in Computer Science"]}
    jd_prof = {"skills": ["Python", "Deep Learning", "Docker", "Git"], "experience_years": 4.0, "education": ["Master in Computer Science"]}
    
    ans = scorer.calculate_scores(
        res_prof, 
        jd_prof, 
        "John Doe has Python, Machine Learning, and Git skills.", 
        "We are looking for a developer with Python, Deep Learning, Docker, and Git. Master's degree preferred. 4 years of experience.",
        api_key=None
    )
    print("ATS Score Result:")
    print(ans)
