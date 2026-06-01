import os
import logging
from fpdf import FPDF

logger = logging.getLogger(__name__)

class SimplePDF(FPDF):
    def header(self):
        self.set_fill_color(31, 78, 121)
        self.rect(0, 0, 210, 8, "F")
        self.set_y(12)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, "Generated Sample Document for AI Recruiter testing", align="C")

def create_pdf(filename: str, content: dict):
    pdf = SimplePDF()
    pdf.add_page()
    
    # Title/Header
    pdf.set_font("helvetica", "B", 18)
    pdf.set_text_color(31, 78, 121)
    pdf.cell(0, 10, content.get("title", "Document").upper(), ln=True)
    
    # Contact info / metadata
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    if "meta" in content:
        pdf.cell(0, 5, content["meta"], ln=True)
    pdf.ln(5)
    
    pdf.set_draw_color(31, 78, 121)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    # Sections
    for section_title, paragraphs in content.get("sections", {}).items():
        pdf.set_font("helvetica", "B", 12)
        pdf.set_text_color(31, 78, 121)
        pdf.cell(0, 6, section_title, ln=True)
        pdf.ln(1)
        
        pdf.set_font("helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        for para in paragraphs:
            pdf.multi_cell(0, 5, para)
            pdf.ln(2)
        pdf.ln(3)
        
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    pdf.output(filename)
    logger.info(f"Generated PDF: {filename}")

def build_all_samples(target_dir: str = "."):
    # 1. Job Description PDF
    jd_content = {
        "title": "Job Specification: Python Developer",
        "meta": "Position: Backend Engineer  |  Experience Required: 4+ Years  |  Location: Remote",
        "sections": {
            "ROLE OVERVIEW": [
                "We are seeking a skilled Backend Developer to join our core product engineering team. You will be responsible for designing and scaling server-side APIs, managing relational databases, and deploying containerized microservices."
            ],
            "CORE REQUIREMENTS": [
                "- Strong experience in Python programming language.",
                "- Hands-on development experience with Python web frameworks like Flask, Django, or FastAPI.",
                "- Strong knowledge of SQL relational databases (PostgreSQL or MySQL).",
                "- Familiarity with DevOps workflows: Docker containers, GIT version control, and AWS cloud solutions.",
                "- Minimum of 4 years of professional experience in backend development."
            ],
            "EDUCATION": [
                "- Bachelor's or Master's degree in Computer Science, Software Engineering, or related technical field."
            ]
        }
    }
    create_pdf(os.path.join(target_dir, "job_descriptions", "python_developer_jd.pdf"), jd_content)

    # 2. Alice Smith Resume (Good Match)
    alice_content = {
        "title": "Alice Smith",
        "meta": "Email: alice.smith@email.com  |  Phone: +1 555 123 4567  |  Location: Chicago, IL",
        "sections": {
            "PROFESSIONAL SUMMARY": [
                "Result-oriented Backend Engineer with over 5 years of professional experience building and scaling robust Python web applications. Expert in API design, SQL database optimizations, and containerized deployment workflows."
            ],
            "TECHNICAL SKILLS": [
                "Languages: Python, SQL, JavaScript, HTML, CSS",
                "Frameworks: Flask, Django, FastAPI, React",
                "Databases: PostgreSQL, MySQL, Redis, MongoDB",
                "DevOps & Tools: Docker, AWS (EC2, S3), Git, Jenkins, Agile methodologies"
            ],
            "EXPERIENCE": [
                "Senior Backend Developer | TechCorp Solutions (2022 - Present)",
                "- Designed and maintained REST APIs using Python, FastAPI, and PostgreSQL, serving over 100k daily active users.",
                "- Containerized existing legacy microservices using Docker, streamlining CI/CD deployment times by 35%.",
                "- Optimized SQL database schemas and queries, reducing average query response latency by 50%.",
                "",
                "Software Engineer | WebCraft Labs (2020 - 2022)",
                "- Built and maintained robust database-driven web portals using Python and Django.",
                "- Collaborated closely with front-end teams using React to construct seamless user flows."
            ],
            "EDUCATION": [
                "Master of Science in Computer Science | State Technical University (Graduated 2020)",
                "Bachelor of Science in Software Engineering | State College (Graduated 2018)"
            ]
        }
    }
    create_pdf(os.path.join(target_dir, "resumes", "alice_smith_resume.pdf"), alice_content)

    # 3. Bob Jones Resume (Poor Match - Frontend developer)
    bob_content = {
        "title": "Bob Jones",
        "meta": "Email: bob.jones@email.com  |  Phone: +1 555 987 6543  |  Location: Seattle, WA",
        "sections": {
            "PROFESSIONAL SUMMARY": [
                "Creative Frontend Developer with 3 years of hands-on experience designing beautiful, interactive, and responsive web applications. Specialized in modern JavaScript frameworks and user experience design."
            ],
            "TECHNICAL SKILLS": [
                "Languages: JavaScript, TypeScript, HTML5, CSS3, Sass, SQL",
                "Frameworks: React, Next.js, Vue, Bootstrap, Tailwind CSS",
                "Tools & Concepts: Git, Webpack, Figma, UI/UX Design, REST APIs"
            ],
            "EXPERIENCE": [
                "Frontend Web Developer | PixelCraft Studio (2021 - Present)",
                "- Crafted responsive, stateful web applications using React and Next.js, raising user engagement metrics by 25%.",
                "- Translated Figma design mockups into pixel-perfect, clean, and modular HTML/CSS components.",
                "- Integrated backend REST APIs and handled frontend client-side state management."
            ],
            "EDUCATION": [
                "Bachelor of Arts in Interaction Design | Northwest Art Institute (Graduated 2021)"
            ]
        }
    }
    create_pdf(os.path.join(target_dir, "resumes", "bob_jones_resume.pdf"), bob_content)

    # 4. Charlie Brown Resume (Medium Match - Data Scientist)
    charlie_content = {
        "title": "Charlie Brown",
        "meta": "Email: charlie.brown@email.com  |  Phone: +1 555 444 8888  |  Location: Boston, MA",
        "sections": {
            "PROFESSIONAL SUMMARY": [
                "Analytical Data Scientist with 4 years of experience applying machine learning algorithms, statistical analysis, and deep neural networks to extract business insights and automate text analysis pipelines."
            ],
            "TECHNICAL SKILLS": [
                "Languages: Python, R, SQL, MATLAB",
                "Data Science / ML: Pandas, Numpy, Scikit-learn, PyTorch, TensorFlow, Natural Language Processing (NLP)",
                "Visualization: Matplotlib, Seaborn, Tableau, Power BI",
                "Tools: Git, Jupyter Notebook, SQL Server"
            ],
            "EXPERIENCE": [
                "Data Scientist | Insights Analytics Co. (2022 - Present)",
                "- Built NLP pipelines using Python and PyTorch to classify customer reviews, increasing support efficiency by 30%.",
                "- Conducted predictive modeling and statistical regression analyses on large datasets using Pandas and Scikit-learn.",
                "- Query and extract analytical data tables using SQL Server databases."
            ],
            "EDUCATION": [
                "Master of Science in Data Analytics | Boston Tech (Graduated 2022)",
                "Bachelor of Science in Mathematics | Boston College (Graduated 2020)"
            ]
        }
    }
    create_pdf(os.path.join(target_dir, "resumes", "charlie_brown_resume.pdf"), charlie_content)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    build_all_samples(script_dir)
