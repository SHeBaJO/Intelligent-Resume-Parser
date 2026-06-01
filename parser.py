import re
import os
import logging
import json
from typing import Dict, Any, List
import pypdf
import docx

logger = logging.getLogger(__name__)

# Predefined skill dictionary for fallback local parsing
SKILL_KEYWORDS = {
    "Languages": ["python", "javascript", "typescript", "java", "c++", "c#", "ruby", "go", "rust", "swift", "kotlin", "php", "sql", "html", "css", "r", "scala", "shell", "bash"],
    "Frameworks/Libraries": ["react", "angular", "vue", "django", "flask", "fastapi", "spring boot", "express", "laravel", "rails", "node.js", "next.js", "bootstrap", "tailwind", "jquery", "flutter", "react native"],
    "Data Science/ML": ["pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "spacy", "nltk", "opencv", "matplotlib", "seaborn", "hugging face", "transformers", "xgboost", "lightgbm", "llm", "rag", "embeddings"],
    "Databases": ["postgresql", "mysql", "mongodb", "sqlite", "redis", "cassandra", "dynamodb", "neo4j", "oracle", "sql server", "firebase"],
    "DevOps/Cloud": ["aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git", "github", "gitlab", "terraform", "ansible", "ci/cd", "linux", "nginx", "apache"],
    "Tools/Concepts": ["agile", "scrum", "jira", "confluence", "tableau", "power bi", "excel", "api", "rest api", "graphql", "grpc", "microservices", "system design"]
}

# Flat list of all skills for quick search
ALL_SKILLS_FLAT = [skill for sublist in SKILL_KEYWORDS.values() for skill in sublist]

class ResumeParser:
    """
    Parses resume PDF/DOCX files. Uses rule-based processing for offline capability,
    and Gemini LLM refinement for structured JSON output if an API key is provided.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key

    def extract_text(self, file_path: str) -> str:
        """
        Extracts raw text from a PDF or DOCX file.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        _, ext = os.path.splitext(file_path.lower())
        
        if ext == ".pdf":
            return self._extract_pdf_text(file_path)
        elif ext == ".docx":
            return self._extract_docx_text(file_path)
        else:
            # Fallback to reading as generic text if it's text-like
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            except Exception as e:
                raise ValueError(f"Unsupported file format: {ext}. Detailed error: {e}")

    def _extract_pdf_text(self, file_path: str) -> str:
        text = ""
        try:
            with open(file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
        return text

    def _extract_docx_text(self, file_path: str) -> str:
        text = ""
        try:
            doc = docx.Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    text += " | ".join(row_text) + "\n"
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
        return text

    def clean_text(self, text: str) -> str:
        """
        Cleans extracted raw text.
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def parse_locally(self, text: str) -> Dict[str, Any]:
        """
        Extracts basic metadata from text offline using regex and dictionaries.
        """
        profile = {
            "name": "Unknown Candidate",
            "email": "",
            "phone": "",
            "skills": [],
            "experience_years": 0.0,
            "education": [],
            "certifications": [],
            "summary": ""
        }

        # 1. Extract email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
        if email_match:
            profile["email"] = email_match.group(0)

        # 2. Extract phone number
        phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', text)
        if phone_match:
            profile["phone"] = phone_match.group(0)

        # 3. Try to extract name (assume it is in the first 100 characters, capitalizing words)
        # Standard approach: first non-empty lines before email
        lines = [line.strip() for line in text.split('\n') if line.strip()][:5]
        if lines:
            # Basic cleaning for name
            for line in lines:
                if len(line) < 30 and not any(kw in line.lower() for kw in ["resume", "curriculum", "email", "phone", "contact"]):
                    words = line.split()
                    if len(words) >= 2 and all(w[0].isupper() for w in words if w[0].isalpha()):
                        profile["name"] = line
                        break

        # 4. Extract Skills using vocabulary matching
        text_lower = text.lower()
        found_skills = []
        for skill in ALL_SKILLS_FLAT:
            # Word boundary check for short skills like 'r', 'go', 'aws'
            if len(skill) <= 3:
                pattern = r'\b' + re.escape(skill) + r'\b'
            else:
                pattern = re.escape(skill)
                
            if re.search(pattern, text_lower):
                # Capitalize nicely
                cap_skill = skill.upper() if len(skill) <= 3 else skill.title()
                # Correct some common capitalizations
                corrections = {"Node.Js": "Node.js", "Next.Js": "Next.js", "React Native": "React Native", "Sql": "SQL", "Html": "HTML", "Css": "CSS"}
                found_skills.append(corrections.get(cap_skill, cap_skill))
                
        profile["skills"] = list(set(found_skills))

        # 5. Rough Experience extraction (look for years range or direct mention)
        exp_mentions = re.findall(r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience', text_lower)
        if exp_mentions:
            try:
                profile["experience_years"] = max(float(x) for x in exp_mentions)
            except ValueError:
                pass
        else:
            # Parse dates like 2018 - 2022 to estimate years
            year_matches = re.findall(r'\b(19\d{2}|20\d{2})\b', text)
            if year_matches:
                years = [int(y) for y in year_matches]
                min_year, max_year = min(years), max(years)
                # Ensure it's sensible (e.g. graduation/job year)
                if min_year >= 1990 and max_year <= 2030:
                    span = max_year - min_year
                    if span > 0:
                        profile["experience_years"] = float(span)

        # 6. Education detection
        edu_keywords = ["bachelor", "master", "phd", "b.s", "m.s", "b.tech", "m.tech", "degree", "university", "college", "mba"]
        edu_entries = []
        for line in text.split('\n'):
            line_str = line.strip()
            if any(keyword in line_str.lower() for keyword in edu_keywords) and len(line_str) < 100:
                edu_entries.append(line_str)
        profile["education"] = list(set(edu_entries))[:3]

        # 7. Certifications detection
        cert_keywords = ["certified", "certification", "certificate", "aws", "gcp", "azure", "scrum", "pmp", "cisco", "ccna"]
        cert_entries = []
        for line in text.split('\n'):
            line_str = line.strip()
            if any(keyword in line_str.lower() for keyword in cert_keywords) and not any(kw in line_str.lower() for kw in edu_keywords) and len(line_str) < 100:
                cert_entries.append(line_str)
        profile["certifications"] = list(set(cert_entries))[:4]

        # 8. Summary (take the first few sentences as summary fallback)
        sentences = [s.strip() for s in re.split(r'[.!?]\s+', text) if s.strip()]
        profile["summary"] = " ".join(sentences[:3])

        return profile

    def parse_with_llm(self, text: str) -> Dict[str, Any]:
        """
        Parses text into a rich structured JSON profile using Gemini API.
        """
        if not self.api_key:
            return self.parse_locally(text)

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            
            # Using the 2.5 flash/pro or similar, or gemini-1.5-flash as standard robust model
            model = genai.GenerativeModel("models/gemini-1.5-flash")
            
            prompt = f"""
            You are an expert ATS (Applicant Tracking System) parser. Parse the following resume text and output a valid JSON document matching the exact schema below.
            Do not output any markdown code blocks, preamble, or comments. Output ONLY the JSON.

            JSON Schema:
            {{
                "name": "Candidate Full Name (extract accurately, look for headers)",
                "email": "Email address",
                "phone": "Phone number",
                "skills": ["Extracted technical/soft skills as a clean list of strings"],
                "experience_years": 5.5, // Total years of professional experience as a float
                "experience_details": [
                    {{
                        "role": "Job Title",
                        "company": "Company Name",
                        "duration": "e.g., June 2021 - Present or 2 years",
                        "description": "Short bullet point summary of duties"
                    }}
                ],
                "education": [
                    {{
                        "degree": "Degree (e.g. B.S. in Computer Science)",
                        "institution": "University / College Name",
                        "year": "Graduation Year"
                    }}
                ],
                "certifications": ["List of certifications"],
                "summary": "Professional summary statement summarizing their background"
            }}

            Resume Text:
            {text}
            """
            
            response = model.generate_content(prompt)
            raw_response = response.text.strip()
            
            # Clean markdown codeblocks if LLM returned them
            if raw_response.startswith("```json"):
                raw_response = raw_response[7:]
            if raw_response.endswith("```"):
                raw_response = raw_response[:-3]
            raw_response = raw_response.strip()

            parsed_json = json.loads(raw_response)
            
            # Post-processing checks to ensure data matches expected type
            if "skills" not in parsed_json or not isinstance(parsed_json["skills"], list):
                parsed_json["skills"] = []
            if "experience_years" not in parsed_json:
                parsed_json["experience_years"] = 0.0
            else:
                try:
                    parsed_json["experience_years"] = float(parsed_json["experience_years"])
                except (ValueError, TypeError):
                    parsed_json["experience_years"] = 0.0
            
            return parsed_json
            
        except Exception as e:
            logger.error(f"Error parsing with Gemini: {e}. Falling back to local parsing.")
            return self.parse_locally(text)

if __name__ == "__main__":
    # Test stub
    parser = ResumeParser()
    sample_text = """
    John Doe
    john.doe@email.com | +1 (123) 456-7890
    Professional Summary:
    Experienced Python Developer with 5 years of experience in Django and Machine Learning.
    
    Education:
    B.S. in Computer Science - Tech University (2020)
    
    Skills:
    Python, Django, SQL, PyTorch, Docker, Git.
    
    Certifications:
    AWS Certified Cloud Practitioner (2022)
    """
    res = parser.parse_locally(sample_text)
    print("Local Parse Results:")
    print(json.dumps(res, indent=2))
