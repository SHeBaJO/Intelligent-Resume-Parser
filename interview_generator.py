import logging
import json
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class InterviewQuestionGenerator:
    """
    Generates tailored interview questions (HR, Technical, Behavioral, Skill-specific)
    based on the candidate's resume and the job requirements.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key

    def generate_questions(
        self, 
        resume_profile: Dict[str, Any], 
        jd_profile: Dict[str, Any],
        api_key: str = None
    ) -> List[Dict[str, Any]]:
        """
        Generates interview questions. Uses Gemini if api_key is available,
        otherwise falls back to rule-based generation.
        """
        key = api_key or self.api_key
        if key:
            try:
                return self._generate_with_llm(resume_profile, jd_profile, key)
            except Exception as e:
                logger.error(f"Error generating questions with Gemini: {e}. Using fallback.")
                
        return self._generate_fallback(resume_profile, jd_profile)

    def _generate_with_llm(
        self, 
        resume_profile: Dict[str, Any], 
        jd_profile: Dict[str, Any], 
        api_key: str
    ) -> List[Dict[str, Any]]:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("models/gemini-1.5-flash")
        
        prompt = f"""
        You are an expert interviewer. Generate a structured interview questionnaire for a candidate based on their resume profile and the job description details below.
        
        Generate exactly 6 questions in total, categorized into:
        - 1 HR Question
        - 2 Technical Questions (probing resume skills and JD gaps)
        - 2 Behavioral Questions (using the STAR format: Situation, Task, Action, Result)
        - 1 Skill-specific Question (focused on a specific advanced tool or framework they list)
        
        Format the output as a valid JSON list of objects matching the schema below.
        Do not output any markdown code blocks, preamble, or commentary. Output ONLY the JSON.

        JSON Schema:
        [
            {{
                "category": "HR" | "Technical" | "Behavioral" | "Skill-specific",
                "question": "The question text",
                "expected_answer": "What a good answer should include or demonstrate",
                "difficulty": "Easy" | "Medium" | "Hard",
                "evaluator_tip": "Advice for the interviewer on what cues or red flags to look for"
            }}
        ]

        Candidate Profile:
        {json.dumps(resume_profile, indent=2)}

        Job Description Requirements:
        {json.dumps(jd_profile, indent=2)}
        """
        
        response = model.generate_content(prompt)
        raw_response = response.text.strip()
        
        # Clean markdown codeblocks
        if raw_response.startswith("```json"):
            raw_response = raw_response[7:]
        if raw_response.endswith("```"):
            raw_response = raw_response[:-3]
        raw_response = raw_response.strip()
        
        return json.loads(raw_response)

    def _generate_fallback(self, resume_profile: Dict[str, Any], jd_profile: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generates standard questions offline when LLM API is unavailable.
        """
        skills = resume_profile.get("skills", [])
        jd_skills = jd_profile.get("skills", [])
        
        # Choose some matching and missing skills for technical questions
        tech_skills_to_ask = [s for s in skills if s in jd_skills][:2]
        if len(tech_skills_to_ask) < 2:
            tech_skills_to_ask += [s for s in jd_skills if s not in skills][:2 - len(tech_skills_to_ask)]
        # Default skills if list is empty
        if not tech_skills_to_ask:
            tech_skills_to_ask = ["Python", "SQL"]

        questions = [
            # HR Question
            {
                "category": "HR",
                "question": "Can you walk me through your background and explain why you're interested in this role?",
                "expected_answer": "Should articulate interest in company mission, explain how their past experiences align, and show clear career alignment.",
                "difficulty": "Easy",
                "evaluator_tip": "Look for enthusiasm, structure, and check if they researched the company profile."
            },
            # Tech Question 1
            {
                "category": "Technical",
                "question": f"In your resume, you highlighted experience with {tech_skills_to_ask[0]}. Can you explain a complex project where you applied this, and what challenges you overcame?",
                "expected_answer": f"Explanation of a specific project, details on their hands-on usage of {tech_skills_to_ask[0]}, description of an engineering bottleneck and how they solved it.",
                "difficulty": "Medium",
                "evaluator_tip": "Ensure they describe *their* contribution, not just the team's, and demonstrate deep problem-solving skills."
            }
        ]
        
        if len(tech_skills_to_ask) > 1:
            questions.append({
                "category": "Technical",
                "question": f"What are the best practices when designing systems that use {tech_skills_to_ask[1]}? How do you ensure high performance and scalability?",
                "expected_answer": "Discussion of caching, query optimization, clean architecture, automated testing, and scaling patterns.",
                "difficulty": "Hard",
                "evaluator_tip": "Check if they mention real-world constraints like cost, network latency, or maintainability."
            })
            
        questions.extend([
            # Behavioral 1
            {
                "category": "Behavioral",
                "question": "Describe a situation where you had a disagreement with a team member on a technical design. How did you resolve it?",
                "expected_answer": "Should follow STAR method. Acknowledge different viewpoints, detail healthy communication, objective analysis of trade-offs, and consensus building.",
                "difficulty": "Medium",
                "evaluator_tip": "Ensure they don't bash colleagues. Look for high emotional intelligence (EQ) and active listening skills."
            },
            # Behavioral 2
            {
                "category": "Behavioral",
                "question": "Tell me about a time when you were working on a critical task with a tight deadline, and things went wrong. How did you handle the situation?",
                "expected_answer": "Detail prioritization, transparent communication with stakeholders, quick troubleshooting, and post-mortem learning.",
                "difficulty": "Hard",
                "evaluator_tip": "Look for resilience, adaptability, and check if they blame others or take ownership."
            },
            # Skill specific
            {
                "category": "Skill-specific",
                "question": "Explain the difference between working with SQL (relational) database schemas versus NoSQL (non-relational) databases. When would you choose one over the other?",
                "expected_answer": "Relational: ACID compliance, structured data, complex joins. Non-relational: horizontal scalability, schema flexibility, document/key-value storage. Choice depends on read/write frequency and data structures.",
                "difficulty": "Medium",
                "evaluator_tip": "Listen for practical scenarios and concrete tradeoffs, rather than just textbook definitions."
            }
        ])

        return questions[:6]

if __name__ == "__main__":
    generator = InterviewQuestionGenerator()
    res = generator.generate_questions({"skills": ["Python", "AWS"]}, {"skills": ["Python", "Docker"]})
    print("Fallback Questions:")
    print(json.dumps(res, indent=2))
