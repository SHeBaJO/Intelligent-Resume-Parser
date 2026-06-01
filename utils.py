import os
import sqlite3
import logging
import json
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple
from fpdf import FPDF

logger = logging.getLogger(__name__)

# Constants
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidates_history.db")

# ----------------------------------------------------
# 1. Database Operations (SQLite)
# ----------------------------------------------------
def init_db(db_file: str = DB_PATH):
    """
    Initializes candidate tracking database.
    """
    try:
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        
        # Candidates table
        c.execute("""
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY,
                name TEXT,
                email TEXT,
                phone TEXT,
                skills TEXT,
                experience_years REAL,
                education TEXT,
                certifications TEXT,
                summary TEXT,
                raw_text TEXT,
                cv_filename TEXT,
                upload_timestamp TEXT
            )
        """)
        
        # ATS results table
        c.execute("""
            CREATE TABLE IF NOT EXISTS ats_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT,
                jd_title TEXT,
                overall_score REAL,
                skill_score REAL,
                keyword_score REAL,
                experience_score REAL,
                education_score REAL,
                report_path TEXT,
                timestamp TEXT,
                FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info("SQLite Database initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing SQLite Database: {e}")

def save_candidate_profile(candidate_id: str, profile: Dict[str, Any], raw_text: str, filename: str) -> bool:
    """
    Saves candidate metadata and raw text to SQLite.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Convert lists to JSON strings for storing
        skills_str = json.dumps(profile.get("skills", []))
        edu_str = json.dumps(profile.get("education", []))
        certs_str = json.dumps(profile.get("certifications", []))
        
        c.execute("""
            INSERT OR REPLACE INTO candidates 
            (candidate_id, name, email, phone, skills, experience_years, education, certifications, summary, raw_text, cv_filename, upload_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            candidate_id,
            profile.get("name", "Unknown Candidate"),
            profile.get("email", ""),
            profile.get("phone", ""),
            skills_str,
            profile.get("experience_years", 0.0),
            edu_str,
            certs_str,
            profile.get("summary", ""),
            raw_text,
            filename,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error saving candidate profile: {e}")
        return False

def save_ats_run(candidate_id: str, jd_title: str, scores: Dict[str, Any], report_path: str) -> bool:
    """
    Saves ATS match score run details.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        c.execute("""
            INSERT INTO ats_results 
            (candidate_id, jd_title, overall_score, skill_score, keyword_score, experience_score, education_score, report_path, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            candidate_id,
            jd_title,
            scores.get("overall_score", 0.0),
            scores.get("skill_match_score", 0.0),
            scores.get("keyword_optimization_score", 0.0),
            scores.get("experience_relevance_score", 0.0),
            scores.get("education_relevance_score", 0.0),
            report_path,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error saving ATS result: {e}")
        return False

def get_candidates_list() -> List[Dict[str, Any]]:
    """
    Retrieves all candidates stored in the database.
    """
    results_list = []
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT * FROM candidates ORDER BY upload_timestamp DESC")
        rows = c.fetchall()
        for row in rows:
            res_dict = dict(row)
            # Decode JSON lists back
            res_dict["skills"] = json.loads(res_dict["skills"])
            res_dict["education"] = json.loads(res_dict["education"])
            res_dict["certifications"] = json.loads(res_dict["certifications"])
            results_list.append(res_dict)
        conn.close()
    except Exception as e:
        logger.error(f"Error loading candidates: {e}")
    return results_list

def search_candidates_db(search_query: str) -> List[Dict[str, Any]]:
    """
    Searches candidates by name, email, or skills.
    """
    results_list = []
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        # Simple LIKE query across name, email, and skills
        like_query = f"%{search_query}%"
        c.execute("""
            SELECT * FROM candidates 
            WHERE name LIKE ? OR email LIKE ? OR skills LIKE ? OR raw_text LIKE ?
            ORDER BY upload_timestamp DESC
        """, (like_query, like_query, like_query, like_query))
        
        rows = c.fetchall()
        for row in rows:
            res_dict = dict(row)
            res_dict["skills"] = json.loads(res_dict["skills"])
            res_dict["education"] = json.loads(res_dict["education"])
            res_dict["certifications"] = json.loads(res_dict["certifications"])
            results_list.append(res_dict)
        conn.close()
    except Exception as e:
        logger.error(f"Error searching candidates: {e}")
    return results_list

def delete_candidate_from_db(candidate_id: str) -> bool:
    """
    Removes a candidate from the history database.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM candidates WHERE candidate_id = ?", (candidate_id,))
        c.execute("DELETE FROM ats_results WHERE candidate_id = ?", (candidate_id,))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error deleting candidate: {e}")
        return False

# ----------------------------------------------------
# 2. PDF Report Exporter
# ----------------------------------------------------
class PDFReport(FPDF):
    def header(self):
        # Top decorative bar
        self.set_fill_color(31, 78, 121)  # Deep Navy Blue
        self.rect(0, 0, 210, 10, "F")
        self.set_y(15)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()} | AI Resume Screening & ATS Matcher", align="C")

def generate_pdf_report(
    candidate_profile: Dict[str, Any], 
    jd_title: str, 
    scores: Dict[str, Any], 
    output_dir: str = "outputs"
) -> str:
    """
    Generates a high-quality PDF report showing detailed candidate ATS fit and analysis.
    """
    os.makedirs(output_dir, exist_ok=True)
    pdf_filename = f"{candidate_profile.get('candidate_id', 'candidate')}_ats_report.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)
    
    pdf = PDFReport()
    pdf.add_page()
    
    # Candidate Title
    pdf.set_font("helvetica", "B", 20)
    pdf.set_text_color(31, 78, 121)
    pdf.cell(0, 10, candidate_profile.get("name", "Candidate Report").upper(), ln=True)
    
    # Subhead metadata
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    email = candidate_profile.get("email", "N/A")
    phone = candidate_profile.get("phone", "N/A")
    pdf.cell(0, 5, f"Email: {email}  |  Phone: {phone}", ln=True)
    pdf.cell(0, 5, f"Target Position: {jd_title}", ln=True)
    pdf.cell(0, 5, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(10)
    
    # Draw solid separator line
    pdf.set_draw_color(31, 78, 121)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    # SCORE SUMMARY SECTION
    pdf.set_font("helvetica", "B", 14)
    pdf.set_text_color(31, 78, 121)
    pdf.cell(0, 8, "ATS SCORING SYSTEM SUMMARY", ln=True)
    pdf.ln(3)
    
    # Overall score banner
    overall = scores.get("overall_score", 0.0)
    pdf.set_font("helvetica", "B", 24)
    if overall >= 80:
        pdf.set_text_color(46, 125, 50)  # Green
        status_label = "STRONG FIT"
    elif overall >= 60:
        pdf.set_text_color(239, 108, 0)  # Orange
        status_label = "POTENTIAL MATCH"
    else:
        pdf.set_text_color(198, 40, 40)  # Red
        status_label = "NOT ALIGNED"
        
    pdf.cell(0, 10, f"OVERALL ATS COMPATIBILITY: {overall}%  ({status_label})", ln=True)
    pdf.ln(5)
    
    # Breakdown table
    pdf.set_font("helvetica", "B", 10)
    pdf.set_text_color(255, 255, 255)
    pdf.set_fill_color(31, 78, 121)
    
    # Header cells
    pdf.cell(100, 7, "Evaluation Category", border=1, fill=True)
    pdf.cell(45, 7, "Weight", border=1, fill=True, align="C")
    pdf.cell(45, 7, "Match Score", border=1, fill=True, align="C")
    pdf.ln()
    
    # Rows
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    
    breakdown = [
        ("Skill Match Percentage", "40%", f"{scores.get('skill_match_score', 0)}%"),
        ("Experience Relevance", "25%", f"{scores.get('experience_relevance_score', 0)}%"),
        ("Keyword Optimization", "20%", f"{scores.get('keyword_optimization_score', 0)}%"),
        ("Education Relevance", "15%", f"{scores.get('education_relevance_score', 0)}%")
    ]
    
    for cat, wt, val in breakdown:
        pdf.cell(100, 7, cat, border=1)
        pdf.cell(45, 7, wt, border=1, align="C")
        pdf.cell(45, 7, val, border=1, align="C")
        pdf.ln()
    pdf.ln(8)
    
    # DETAILED FEEDBACK SECTION
    pdf.set_font("helvetica", "B", 12)
    pdf.set_text_color(31, 78, 121)
    pdf.cell(0, 8, "DETAILED ATS GAP ANALYSIS", ln=True)
    pdf.ln(2)
    
    pdf.set_font("helvetica", "", 10)
    # Matched skills
    matched = scores.get("skill_details", {}).get("matched_skills", [])
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(0, 6, f"Matched Skills ({len(matched)}):", ln=True)
    pdf.set_font("helvetica", "", 10)
    pdf.multi_cell(0, 5, ", ".join(matched) if matched else "None")
    pdf.ln(3)
    
    # Missing skills
    missing = scores.get("skill_details", {}).get("missing_skills", [])
    pdf.set_font("helvetica", "B", 10)
    pdf.set_text_color(198, 40, 40)
    pdf.cell(0, 6, f"Missing Critical Skills ({len(missing)}):", ln=True)
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 5, ", ".join(missing) if missing else "None detected")
    pdf.ln(3)
    
    # Experience
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(0, 6, "Experience & Role Assessment:", ln=True)
    pdf.set_font("helvetica", "", 10)
    exp_details = scores.get("experience_details", {})
    pdf.cell(0, 5, f"Candidate Experience: {exp_details.get('resume_years', 0.0)} years | Required: {exp_details.get('required_years', 0.0)} years", ln=True)
    pdf.cell(0, 5, f"Status: {exp_details.get('status', 'N/A')}", ln=True)
    pdf.ln(3)
    
    # Education
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(0, 6, "Education Assessment:", ln=True)
    pdf.set_font("helvetica", "", 10)
    edu_details = scores.get("education_details", {})
    pdf.cell(0, 5, f"Status: {edu_details.get('status', 'N/A')}", ln=True)
    pdf.ln(10)
    
    # RECOMMENDATIONS
    pdf.set_fill_color(240, 244, 248)  # Light blue background callout
    pdf.rect(10, pdf.get_y(), 190, 40, "F")
    
    pdf.set_y(pdf.get_y() + 2)
    pdf.set_x(12)
    pdf.set_font("helvetica", "B", 11)
    pdf.set_text_color(31, 78, 121)
    pdf.cell(0, 6, "AI RECRUITER ACTION RECOMMENDATION", ln=True)
    
    rec_type, action_bullets = get_hiring_recommendation(overall, exp_details.get('resume_years', 0.0))
    pdf.set_font("helvetica", "B", 10)
    pdf.set_x(12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 5, f"Hiring Decision Level: {rec_type}", ln=True)
    
    pdf.set_font("helvetica", "", 9)
    for bullet in action_bullets[:3]:
        pdf.set_x(15)
        pdf.cell(0, 4.5, f"- {bullet}", ln=True)
        
    pdf.output(pdf_path)
    return pdf_path

# ----------------------------------------------------
# 3. Recommendations & Personality Analyser Simulation
# ----------------------------------------------------
def get_hiring_recommendation(overall_score: float, exp_years: float) -> Tuple[str, List[str]]:
    """
    Computes a recruitment rating and actionable bullets.
    """
    if overall_score >= 80:
        rec_type = "HIGHLY RECOMMEND (Fast-Track Interview)"
        bullets = [
            "Proceed immediately with technical panel assessment.",
            "Candidate displays exceptional alignment on key skills and required experience.",
            "Assign advanced technical questions and skip general HR screen."
        ]
    elif overall_score >= 60:
        rec_type = "RECOMMEND FOR CONSIDERATION (Initial HR Screen)"
        bullets = [
            "Schedule a standard 15-minute phone screen to gauge cultural fit and verify experience.",
            "Candidate shows solid skills, but lacks minor secondary tools or minor certifications.",
            "Probe on candidate's willingness to adapt and learn the tools noted in the skill gap analysis."
        ]
    else:
        rec_type = "NOT RECOMMENDED (Keep on File)"
        bullets = [
            "Send standard polite rejection or keep on file for future matching roles.",
            "Mismatch in core technical skills and/or experience level requirements.",
            "Consider for lower-level or specialized positions that match their narrow skill profile."
        ]
    return rec_type, bullets

def simulate_personality_analysis(text: str) -> Dict[str, Any]:
    """
    Simulates personality markers (Ocean model) from resume summary and experience.
    """
    # Count some key action verbs
    openness_words = ["designed", "innovated", "created", "research", "exploration", "architecture", "ml", "learning"]
    consci_words = ["managed", "optimized", "delivered", "coordinated", "metrics", "tested", "accuracy", "agile"]
    extra_words = ["led", "presented", "collaborated", "mentored", "team", "client", "spoke", "communication"]
    agree_words = ["supported", "helped", "shared", "contributed", "assisted", "culture", "empathy", "coached"]
    
    text_lower = text.lower()
    
    def get_score(word_list) -> int:
        count = sum(len(re.findall(r'\b' + re.escape(w) + r'\b', text_lower)) for w in word_list)
        # Map count 0-5 to score 60-95
        return min(95, 60 + (count * 7))

    return {
        "Openness to Experience": get_score(openness_words),
        "Conscientiousness": get_score(consci_words),
        "Extraversion": get_score(extra_words),
        "Agreeableness": get_score(agree_words),
        "Emotional Stability": 75  # Default baseline
    }

# ----------------------------------------------------
# 4. LinkedIn Analyzer Simulation
# ----------------------------------------------------
def simulate_linkedin_analysis(url: str) -> Dict[str, Any]:
    """
    Simulates LinkedIn parsing to extract additional skills and check profile optimization.
    """
    if not url or "linkedin.com" not in url.lower():
        return {"success": False, "error": "Invalid LinkedIn URL format."}

    # Deterministic simulation based on the URL name
    handle = url.split('/')[-1] if '/' in url else "professional"
    
    return {
        "success": True,
        "name": handle.replace('-', ' ').title(),
        "headline": "Senior Software Architect | Cloud Expert | Speaker",
        "connection_count": "500+ connections",
        "profile_optimization_score": 85,
        "suggestions": [
            "Add a customized banner related to Software Architecture.",
            "Incorporate more keyword-rich action descriptions in the current role.",
            "Request recommendations from past managers to boost credibility score."
        ],
        "extracted_skills": ["Cloud Architecture", "Leadership", "Technical Mentorship", "System Scalability"]
    }

# ----------------------------------------------------
# 5. Fraud Resume Detector
# ----------------------------------------------------
def detect_resume_fraud(text: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes raw text and structured profile for potential discrepancies
    like date overlaps, unrealistic experiences, and keyword stuffing.
    """
    flags = []
    suspicious_score = 0
    text_lower = text.lower()

    # Rule 1: Experience vs Education graduation year
    # E.g., if graduation year is 2023, and experience_years is 10.0, flag it.
    exp_years = profile.get("experience_years", 0.0)
    edu_list = profile.get("education", [])
    
    grad_year = None
    for edu in edu_list:
        match = re.search(r'\b(20\d{2})\b', str(edu))
        if match:
            grad_year = int(match.group(0))
            break
            
    if grad_year:
        current_year = datetime.now().year
        years_since_grad = current_year - grad_year
        # Allow up to 3 years before graduation (internships, working while studying)
        if exp_years > (years_since_grad + 3) and exp_years > 3.0:
            flags.append(f"Discrepancy: Candidate lists {exp_years} years of experience, but completed education in {grad_year} ({years_since_grad} years ago).")
            suspicious_score += 40

    # Rule 2: Keyword stuffing
    # Check if a single skill keyword is repeated more than 15 times
    words = text_lower.split()
    word_counts = {}
    for w in words:
        # Ignore common short words
        if len(w) > 3:
            word_counts[w] = word_counts.get(w, 0) + 1
            
    stuffed_keywords = [k for k, v in word_counts.items() if v > 18]
    if stuffed_keywords:
        flags.append(f"Keyword stuffing: Words {stuffed_keywords[:3]} are repeated excessively. This might be used to trick ATS systems.")
        suspicious_score += 30

    # Rule 3: Unrealistic years of experience
    if exp_years > 35:
        flags.append("Warning: Listing more than 35 years of professional experience. Confirm historical validity.")
        suspicious_score += 15

    # Rule 4: Plagiarized/Copied template content
    generic_phrases = ["responsible for typing code and fixing bugs", "working in a fast paced team environment"]
    for phrase in generic_phrases:
        if phrase in text_lower:
            flags.append("Boilerplate text: Contains generic resume phrases often copied from online templates.")
            suspicious_score += 10

    # Determine status
    if suspicious_score >= 60:
        status = "High Risk"
    elif suspicious_score >= 30:
        status = "Medium Risk"
    else:
        status = "Low Risk"

    return {
        "status": status,
        "suspicious_score_percentage": suspicious_score,
        "fraud_flags": flags
    }

# ----------------------------------------------------
# 6. Email Outreach Generator
# ----------------------------------------------------
def generate_recruiter_email(candidate_profile: Dict[str, Any], jd_title: str, overall_score: float, missing_skills: List[str]) -> Dict[str, str]:
    """
    Generates standard email drafts for recruiter communication.
    """
    name = candidate_profile.get("name", "Candidate")
    skills_list = ", ".join(missing_skills[:3])
    
    interview_email = f"""Subject: Interview Invitation: {jd_title} - {name}

Dear {name},

Thank you for applying to the {jd_title} position.

Our recruiting team reviewed your application and was highly impressed by your qualifications and project background. We would like to schedule a 30-minute introductory phone call to discuss your experience, career aspirations, and how they align with our goals.

Please let us know your availability over the next few business days.

Best regards,

Talent Acquisition Team
"""

    rejection_email = f"""Subject: Update on your application for {jd_title}

Dear {name},

Thank you for your interest in the {jd_title} position.

We received a large number of applications from highly qualified candidates, and after careful review of your profile, we have decided to move forward with other candidates whose profiles align more closely with our current technical requirements (particularly in tools like: {skills_list}).

We will keep your resume on file for future opportunities that match your background. We wish you the best in your job search.

Best regards,

Talent Acquisition Team
"""

    return {
        "interview_email": interview_email,
        "rejection_email": rejection_email
    }

# ----------------------------------------------------
# 7. Voice Interview Simulator
# ----------------------------------------------------
def simulate_voice_responses(questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Simulates voice responses for candidate answers.
    """
    responses = []
    for q in questions:
        category = q.get("category", "General")
        q_text = q.get("question", "")
        
        # Mocking responses
        if category == "HR":
            ans = "I'm looking for a dynamic role where I can apply my experience in development to scale architectures and learn continuously."
        elif category == "Technical":
            ans = "In my previous project, we had scaling bottlenecks with database queries. I resolved it by implementing caching using Redis and restructuring indexes."
        else:
            ans = "I follow a structured approach to problem solving, analyzing constraints first, drafting a proposal, and collaborating with team members."
            
        responses.append({
            "question": q_text,
            "simulated_candidate_speech": ans,
            "transcription_confidence": 98.4
        })
    return responses

if __name__ == "__main__":
    init_db()
    # Mock profile
    p = {"name": "Test Candidate", "email": "test@domain.com", "phone": "555-0192", "skills": ["Python"], "experience_years": 5.0, "education": ["BS CS"], "certifications": [], "summary": "Developer summary."}
    save_candidate_profile("c_test", p, "Raw resume text here.", "resume.pdf")
    print("Database testing complete.")
