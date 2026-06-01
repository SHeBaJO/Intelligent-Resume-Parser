# AI Resume Screening and ATS Matching System using LLMs and RAG

An intelligent hiring assistant that uploads and parses resumes, matches them with job descriptions, calculates ATS compatibility scores, detects skill gaps, ranks candidates, and generates context-aware interview questions using Gemini LLMs, NLP, and Retrieval-Augmented Generation (RAG).

---

## IEEE Abstract
> **Abstract** — Traditional recruitment pipelines are heavily bottle-necked by the manual screening of candidate applications, leading to high time-to-hire and cognitive fatigue. This paper presents an automated AI-powered Resume Screening and Applicant Tracking System (ATS) leveraging Large Language Models (LLMs), Natural Language Processing (NLP), and Retrieval-Augmented Generation (RAG). The system ingests resumes in PDF and DOCX formats, extracts text, and extracts structural entities using regular expressions, semantic dictionary models, and Generative AI. It implements a hybrid similarity matching engine using Jaccard Similarity and dense vector embeddings (generated locally via Hugging Face's `all-MiniLM-L6-v2`) cached in a local FAISS vector database. The matching engine computes a comprehensive ATS score based on skill overlap, experience metrics, TF-IDF keyword optimization, and education hierarchy. Experimental evaluations show that the RAG pipeline provides contextually accurate semantic matches, and the integrating LLM (Gemini) generates highly tailored, bias-free candidate insights and interview sheets. The system operates locally to ensure privacy, scaling query processing capabilities via vector indexes.

---

## Project Description
This system acts as a professional recruiting assistant, similar to **LinkedIn Recruiter AI, Lever, Greenhouse, or Workday AI**. 

It allows recruiters to:
1. **Bulk-upload Resumes** (PDF/DOCX) and parse candidate details.
2. **Import Job Descriptions** and analyze core requirements.
3. **Compare Candidates** on an automated leaderboard showing custom-calculated match scores (Skill overlap, Experience, TF-IDF Keywords, and Education).
4. **Analyze Gaps**: Identify missing technical tools and keywords.
5. **Chat with Candidates' Data**: Search profiles semantically using a chatbot powered by local FAISS vector search and Gemini.
6. **Plan Interviews**: Generate HR, technical, behavioral (STAR), and skill-specific question lists with expected answers and evaluator tips.
7. **Perform Integrity Checks**: Detect date overlaps, template plagiarism, or keyword stuffing.

---

## Modular Architecture
```
                               +-----------------------------+
                               |     Recruiter Dashboard     |
                               +--------------+--------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
         [ATS Matcher / Screener]                            [AI Recruiter Chat]
                     |                                                 |
+--------------------v--------------------+               +------------v------------+
| PDF/DOCX Parser (pypdf / python-docx)   |               |   FAISS Vector Index    |
+--------------------+--------------------+               +------------+------------+
                     |                                                 |
+--------------------v--------------------+                            | (Retrieves Context)
| Local Skills Extractor & Regex Matches  |                            |
+--------------------+--------------------+                            |
                     | (Optional Gemini API)                           |
+--------------------v--------------------+                            |
| Structural JSON Extractor (Gemini)      |                            |
+--------------------+--------------------+                            |
                     |                                                 |
+--------------------v--------------------+                            |
| Similarity Matcher (Jaccard + Embeds)   |                            |
+--------------------+--------------------+                            |
                     |                                                 |
+--------------------v--------------------+               +------------v------------+
| Overall ATS Score Calculation & Reports |<--------------+ Gemini 1.5 Flash Chat   |
+-----------------------------------------+               +-------------------------+
```

---

## Setup & Installation

### Prerequisites
- Python 3.10 to 3.14 installed on your system.
- An internet connection (for local model download on first run and Gemini API calls).

### Step-by-Step Local Setup

1. **Clone or Navigate to the Directory**:
   ```bash
   cd "C:\Users\Dell\OneDrive\Desktop\Resume analyser"
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the Virtual Environment**:
   - **Windows PowerShell**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows Command Prompt (CMD)**:
     ```cmd
     .\venv\Scripts\activate.bat
     ```
   - **macOS/Linux Terminal**:
     ```bash
     source venv/bin/activate
     ```

4. **Install Dependencies**:
   ```bash
   pip install -r resume_ai/requirements.txt
   ```

5. **Train the local TF-IDF model**:
   ```bash
   python resume_ai/train.py
   ```

6. **Run the Streamlit Application**:
   ```bash
   streamlit run resume_ai/app.py
   ```

---

## API & Environment Configuration
The application does not strictly require an API Key to run. If no key is entered:
- Text parsing will use local regular expressions and skill keyword dictionary mappings.
- Score match calculations will use local Jaccard scoring and local Sentence Transformer embeddings.
- Interview questions will use structured offline templates.

To unlock advanced semantic parsing, conversational chatbot Q&A, and personalized interview questions:
1. Obtain a **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/).
2. You can input the key in the **sidebar field** inside the Streamlit application (persisted in session state).
3. Alternatively, you can set it as an environment variable in your terminal before launching Streamlit:
   - **Windows PowerShell**:
     ```powershell
     $env:GEMINI_API_KEY="your-api-key-here"
     ```
   - **Linux/macOS**:
     ```bash
     export GEMINI_API_KEY="your-api-key-here"
     ```

---

## Deployment Instructions

### 1. Streamlit Cloud
1. Push the code repository (ensuring `resume_ai` is root or configuring root folder) to GitHub.
2. Log in to [Streamlit Share](https://share.streamlit.io/).
3. Click "New App", select your repository, branch, and set main file path to `resume_ai/app.py`.
4. In "Advanced Settings", add the environment variable `GEMINI_API_KEY = your_key` if desired.
5. Deploy. Streamlit Cloud automatically reads `requirements.txt` and sets up the server.

### 2. Hugging Face Spaces
1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) and select **Streamlit** as the SDK.
2. Commit and push the workspace files to the Hugging Face git repository.
3. Hugging Face will install dependencies from `requirements.txt` automatically.
4. Add the `GEMINI_API_KEY` under the "Settings" tab in Spaces secrets.

### 3. Render
1. Create a Web Service on [Render](https://render.com/) linking your GitHub.
2. Select **Python** runtime.
3. Configure the Build Command:
   ```bash
   pip install -r resume_ai/requirements.txt && python resume_ai/train.py
   ```
4. Configure the Start Command:
   ```bash
   streamlit run resume_ai/app.py --server.port $PORT --server.address 0.0.0.0
   ```
5. Add environment variable secrets in Render settings.

### 4. Docker
We have provided a `Dockerfile` inside the `resume_ai/` directory.
1. Build the Docker Image:
   ```bash
   docker build -t resume-ai-system ./resume_ai
   ```
2. Run the Container:
   ```bash
   docker run -p 8501:8501 -e GEMINI_API_KEY="your_api_key" resume-ai-system
   ```
3. Open `http://localhost:8501` in your browser.

---

## Technical Interview Viva Questions & Answers

### 1. What is the difference between Jaccard Similarity and Cosine Similarity in the context of skill matching?
* **Jaccard Similarity** measures the ratio of the intersection of two sets to their union. It is excellent for checking direct, exact matches between two skill lists (e.g., matching the literal string "Python"). However, it cannot identify synonyms.
* **Cosine Similarity** measures the cosine of the angle between two dense vectors in a multi-dimensional space. By embedding the skill strings (e.g. using Sentence-Transformers), it evaluates semantic similarity. Thus, it can recognize that "Deep Learning" is highly aligned with "Neural Networks" even if there is zero literal word overlap.

### 2. How does RAG (Retrieval-Augmented Generation) benefit an ATS candidate search system?
RAG avoids the need to fine-tune large language models on private candidate data. It breaks down raw candidate resumes into smaller text chunks, embeds them, and caches them in a vector database (FAISS). When a recruiter queries the system (e.g., "Which candidate has worked with microservices?"), the system fetches the most relevant text segments from FAISS and inserts them as context into the prompt sent to the LLM (Gemini). This keeps candidate data local, reduces hallucination, and gives contextually grounded answers.

### 3. Why do we chunk resume text, and what is the role of chunk overlap?
Chunking is necessary because LLMs and embedding models have context window limitations, and retrieving a whole resume text might dilute specific technical achievements. By splitting text into segments (e.g., 500 characters), we index localized highlights. An overlap (e.g., 100 characters) ensures that sentences or projects spanning across the split boundary are not cut in half, preserving semantic context across chunks.

### 4. What is FAISS and why is it preferred over simple database queries?
FAISS (Facebook AI Similarity Search) is a library optimized for efficient similarity search of dense vectors. Unlike standard SQL queries that search via exact keyword lookups, FAISS conducts mathematical nearest-neighbor searches (using L2 Euclidean distance or Inner Product) across millions of vectors in milliseconds, allowing rapid semantic lookups in large-scale recruiter candidate pools.

### 5. How does the TF-IDF matching score differ from vector embedding similarity?
* **TF-IDF** (Term Frequency-Inverse Document Frequency) measures the statistical importance of words in a document relative to a corpus. It highlights unique keywords (like "Flask" or "PyTorch") and penalizes common words (like "the" or "develop").
* **Vector Embedding Similarity** models the overall semantic meaning of sentences. A TF-IDF score is sensitive to the exact terms used, making it perfect for keyword optimization checks, whereas embeddings are suited for general profile alignment.

### 6. How is the overall ATS score calculated in this application?
The system uses a weighted combination of four evaluation scores:
- **Skill Match Score (40%)**: The combined rating of Jaccard set overlap and semantic embedding similarity of extracted tech skills.
- **Experience Relevance (25%)**: A comparative score evaluating the candidate's years of experience against the Job Specification request.
- **Keyword Optimization (20%)**: The percentage of key TF-IDF terms from the Job Description found in the candidate resume.
- **Education Relevance (15%)**: Mapped via an educational hierarchy (PhD = 4, Master = 3, Bachelor = 2, Associate = 1) check.

### 7. What is keyword stuffing, and how does your fraud detection module identify it?
Keyword stuffing is the practice of repeatedly inserting keywords into a resume (sometimes invisibly in white text) to manipulate ATS search algorithms. Our fraud detector tokenizes the resume, filters out stop words, and flags any technical term repeated more than 18 times as a potential stuffing risk.

### 8. What is the advantage of using local sentence-transformers models over API-based embeddings?
Local models (like `all-MiniLM-L6-v2`) run entirely on the local host machine. This guarantees:
- **Zero API Cost**: Indexing thousands of resumes doesn't incur embedding API charges.
- **Privacy**: Candidate resume text is not sent to external servers for vector generation.
- **Speed & Offline Capability**: Vectors are generated instantly without network latency.

### 9. How do you handle cases where the Gemini API key is missing or invalid?
The system utilizes a dual-pipeline fallback structure. If no API key is provided, the UI displays warning guides, and the backend routes actions through local processing:
- Resume parsing falls back to regex search and a custom predefined skills list.
- Similarity scores default to local TF-IDF and Jaccard math.
- The Interview Question tab pulls questions from pre-formatted template banks.

### 10. How does the system handle different file types like PDF and DOCX?
The system uses `pypdf`'s `PdfReader` to extract stream text from PDF page segments, and `python-docx`'s `Document` object to read text paragraphs and tables from Microsoft Word (.docx) files, merging the output into a single clean string.

---

## Sample Templates to Copy/Paste

### Sample Job Description (Python Backend Engineer)
```text
We are seeking a Backend Developer with 4 years of experience.
Key requirements:
- Strong experience in Python, Flask, Django, or FastAPI.
- Database experience with SQL, MySQL, or PostgreSQL.
- Experience with deployment tools: Docker, AWS, and Git.
- Master's degree in Computer Science preferred.
```

### Sample Resume (Alice Smith - Python Match)
```text
ALICE SMITH
alice.smith@email.com | +1 555 123 4567

PROFESSIONAL SUMMARY
Dynamic Software Developer with 5 years of professional experience specializing in building scalable backend web applications and databases.

EXPERIENCE
Backend Engineer | TechCorp (2021 - Present)
- Developed REST APIs using Python, Flask, and PostgreSQL.
- Optimized slow SQL queries, reducing page load times by 40%.
- Packaged applications using Docker and deployed onto AWS EC2 instances.

EDUCATION
Master of Science in Computer Science | State University (2021)

SKILLS
Python, Flask, SQL, PostgreSQL, Docker, AWS, Git, Agile.
```
