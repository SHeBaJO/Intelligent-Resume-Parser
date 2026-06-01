import streamlit as st
import os
import sys
import uuid
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Dynamically add the current directory to sys.path to ensure seamless imports
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import system modules
from parser import ResumeParser
from embeddings import EmbeddingsManager
from ats_score import ATSScorer
from rag_pipeline import RAGPipeline
from interview_generator import InterviewQuestionGenerator
from train import LocalMLMatcher
import utils

# ----------------------------------------------------
# Page Configurations & Styling
# ----------------------------------------------------
st.set_page_config(
    page_title="AI Recruiter - Resume Screener & ATS Matcher",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Glassmorphism & Harmonious Palettes)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #1f4e79, #2e7d32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 5px;
    }
    
    .subtitle {
        color: #555555;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    
    .card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #f0f2f6;
        margin-bottom: 20px;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f0f4f8, #e1ecf4);
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        border-left: 5px solid #1f4e79;
        margin-bottom: 15px;
    }
    
    .tag {
        background-color: #e1ecf4;
        color: #1f4e79;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-block;
        margin: 3px;
    }
    
    .missing-tag {
        background-color: #fce4ec;
        color: #c2185b;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        display: inline-block;
        margin: 3px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize database
utils.init_db(os.path.join(current_dir, "candidates_history.db"))

# Initialize Pipeline objects
@st.cache_resource
def load_pipelines():
    embeds = EmbeddingsManager()
    parser = ResumeParser()
    scorer = ATSScorer(embeddings_manager=embeds)
    rag = RAGPipeline(
        db_path=os.path.join(current_dir, "vector_db"), 
        embeddings_manager=embeds
    )
    matcher = LocalMLMatcher(model_dir=os.path.join(current_dir, "models"))
    interviewer = InterviewQuestionGenerator()
    return embeds, parser, scorer, rag, matcher, interviewer

embeddings_mgr, resume_parser, ats_scorer, rag_pipeline, ml_matcher, interview_gen = load_pipelines()

# ----------------------------------------------------
# Sidebar setup
# ----------------------------------------------------
st.sidebar.markdown("<h2 style='text-align: center; color: #1f4e79;'>Recruiter Panel</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# API Key Config (Sidebar)
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Enter your Gemini key to activate advanced LLM features.")
if api_key:
    os.environ["GEMINI_API_KEY"] = api_key
    resume_parser.api_key = api_key
    interview_gen.api_key = api_key
else:
    # Use environment if available
    api_key = os.environ.get("GEMINI_API_KEY", "")
    resume_parser.api_key = api_key
    interview_gen.api_key = api_key

# Navigation Options
menu = st.sidebar.radio(
    "Navigation",
    [
        "📊 Recruiter Dashboard",
        "🔍 Resume Screener & ATS Matcher",
        "💬 AI Recruiter Chatbot",
        "📝 Custom Interview Planner",
        "✨ Advanced Hiring Tools",
        "⚙️ History & Admin Panel"
    ]
)

st.sidebar.markdown("---")
# Quick Stats in Sidebar
candidates = utils.get_candidates_list()
st.sidebar.metric("Total Resumes in DB", len(candidates))
if len(candidates) > 0:
    avg_exp = np.mean([c["experience_years"] for c in candidates])
    st.sidebar.metric("Average Experience", f"{avg_exp:.1f} Yrs")

# ----------------------------------------------------
# Main Content Router
# ----------------------------------------------------

# 1. RECRUITER DASHBOARD
if menu == "📊 Recruiter Dashboard":
    st.markdown("<h1 class='main-title'>Recruiter Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Manage candidate pipelines, analyze skill distribution, and review leaderboards.</p>", unsafe_allow_html=True)
    
    if not candidates:
        st.info("No candidates stored in the system yet. Please head over to the **Resume Screener & ATS Matcher** section to upload your first resume!")
    else:
        # Metrics Top Bar
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("<div class='metric-card'><h3>Active Candidates</h3><h2>{}</h2></div>".format(len(candidates)), unsafe_allow_html=True)
        with col2:
            all_skills = []
            for c in candidates:
                all_skills.extend(c["skills"])
            unique_skills = len(set(all_skills))
            st.markdown("<div class='metric-card'><h3>Unique Skills Tracked</h3><h2>{}</h2></div>".format(unique_skills), unsafe_allow_html=True)
        with col3:
            # Let's count how many have emails
            valid_emails = sum(1 for c in candidates if c["email"])
            st.markdown("<div class='metric-card'><h3>Contactable Candidates</h3><h2>{} / {}</h2></div>".format(valid_emails, len(candidates)), unsafe_allow_html=True)
            
        st.markdown("### Candidate Leaderboard")
        # Load candidate records merged with their highest ATS scores
        conn = sqlite3.connect(os.path.join(current_dir, "candidates_history.db"))
        query = """
            SELECT c.candidate_id, c.name, c.email, c.experience_years, 
                   MAX(r.overall_score) as max_ats_score, r.jd_title, r.timestamp
            FROM candidates c
            LEFT JOIN ats_results r ON c.candidate_id = r.candidate_id
            GROUP BY c.candidate_id
            ORDER BY max_ats_score DESC, c.upload_timestamp DESC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        # Clean columns
        df["max_ats_score"] = df["max_ats_score"].fillna(0.0)
        df["jd_title"] = df["jd_title"].fillna("Not Evaluated")
        df.columns = ["ID", "Name", "Email", "Experience (Years)", "Highest ATS Score (%)", "Job Match Position", "Last Evaluated"]
        
        st.dataframe(
            df,
            column_config={
                "Highest ATS Score (%)": st.column_config.ProgressColumn(
                    "Highest ATS Score (%)",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100
                )
            },
            hide_index=True,
            use_container_width=True
        )
        
        # Grid layout for visualizations
        vis1, vis2 = st.columns(2)
        
        with vis1:
            st.markdown("#### Candidate Experience Distribution")
            fig_exp = px.histogram(
                df, 
                x="Experience (Years)", 
                nbins=10, 
                color_discrete_sequence=["#1f4e79"],
                labels={"count": "Number of Candidates"}
            )
            fig_exp.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=300)
            st.plotly_chart(fig_exp, use_container_width=True)
            
        with vis2:
            st.markdown("#### Most Common Candidate Skills")
            skill_counts = pd.Series(all_skills).value_counts().head(10).reset_index()
            skill_counts.columns = ["Skill", "Count"]
            fig_skills = px.bar(
                skill_counts,
                x="Count",
                y="Skill",
                orientation="h",
                color="Count",
                color_continuous_scale="Viridis",
                height=300
            )
            fig_skills.update_layout(margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_skills, use_container_width=True)

        # Candidate comparison matrix (Heatmap)
        st.markdown("### Match Similarity Matrix")
        st.write("Visualizes similarity alignment scores between candidates based on local TF-IDF descriptions.")
        
        names = [c["name"] for c in candidates[:8]]  # Show top 8 for space
        texts = [c["raw_text"] for c in candidates[:8]]
        
        if len(names) > 1:
            matrix = np.zeros((len(names), len(names)))
            for i in range(len(names)):
                for j in range(len(names)):
                    if i == j:
                        matrix[i][j] = 100.0
                    else:
                        matrix[i][j] = ml_matcher.get_similarity(texts[i], texts[j])
            
            fig_heat = px.imshow(
                matrix,
                x=names,
                y=names,
                color_continuous_scale="Blues",
                text_auto=".1f",
                aspect="auto"
            )
            fig_heat.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=400)
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Upload more candidates to construct the candidate similarity heatmap matrix.")

# 2. RESUME SCREENER & ATS MATCHER
elif menu == "🔍 Resume Screener & ATS Matcher":
    st.markdown("<h1 class='main-title'>Resume Screener & ATS Matcher</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Upload CVs, input requirements, analyze scores, and detect skill gaps.</p>", unsafe_allow_html=True)
    
    # Grid splits for inputs
    col_jd, col_resume = st.columns([2, 3])
    
    with col_jd:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("1. Job Specification")
        
        jd_title_input = st.text_input("Job Position Title", "Senior Backend Developer")
        
        # JD Input format
        jd_mode = st.radio("Input Job Description via:", ["Raw Text", "Upload Specification Document (.pdf/.docx)"])
        
        jd_text = ""
        if jd_mode == "Raw Text":
            jd_text = st.text_area("Paste Job Description Details", height=250, placeholder="Requirements:\n- 5+ years experience in Python and Flask...\n- Strong AWS and Docker skills...")
        else:
            jd_file = st.file_uploader("Upload Job Description File", type=["pdf", "docx"], key="jd_upload")
            if jd_file:
                # Save to disk temporarily
                jd_temp_path = os.path.join(current_dir, "job_descriptions", jd_file.name)
                os.makedirs(os.path.dirname(jd_temp_path), exist_ok=True)
                with open(jd_temp_path, "wb") as f:
                    f.write(jd_file.getbuffer())
                
                try:
                    jd_text = resume_parser.extract_text(jd_temp_path)
                    st.success("Successfully extracted text from Job Description file!")
                except Exception as e:
                    st.error(f"Error parsing JD: {e}")
                    
        st.markdown("</div>", unsafe_allow_html=True)

    with col_resume:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("2. Upload Resume(s)")
        st.write("Select one or multiple PDF or DOCX candidate resumes to screen.")
        
        uploaded_resumes = st.file_uploader("Upload Resumes", type=["pdf", "docx"], accept_multiple_files=True, key="resumes_upload")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Screening action triggers
    if st.button("🚀 Screen Candidates and Run Matcher", use_container_width=True):
        if not jd_text:
            st.error("Please fill in or upload a Job Description to run the screening.")
        elif not uploaded_resumes:
            st.error("Please upload at least one candidate resume PDF/DOCX to screen.")
        else:
            st.info("Parsing specifications and running vector-embed similarity pipelines...")
            
            # Parse Job Description details first
            if api_key:
                jd_profile = resume_parser.parse_with_llm(jd_text)
            else:
                jd_profile = resume_parser.parse_locally(jd_text)
                
            # Process each resume
            screen_results = []
            for resume_file in uploaded_resumes:
                candidate_id = str(uuid.uuid4())[:8]
                res_path = os.path.join(current_dir, "resumes", resume_file.name)
                os.makedirs(os.path.dirname(res_path), exist_ok=True)
                
                with open(res_path, "wb") as f:
                    f.write(resume_file.getbuffer())
                
                try:
                    # Extract text
                    raw_text = resume_parser.extract_text(res_path)
                    
                    # Parse resume metadata
                    if api_key:
                        profile = resume_parser.parse_with_llm(raw_text)
                    else:
                        profile = resume_parser.parse_locally(raw_text)
                        
                    profile["candidate_id"] = candidate_id
                    
                    # Save candidate to SQLite history
                    utils.save_candidate_profile(candidate_id, profile, raw_text, resume_file.name)
                    
                    # Index in FAISS vector database
                    rag_pipeline.add_candidate(candidate_id, profile.get("name"), raw_text, api_key=api_key)
                    
                    # Run ATS Scorer
                    scores = ats_scorer.calculate_scores(profile, jd_profile, raw_text, jd_text, api_key=api_key)
                    
                    # Save ATS run result
                    pdf_report_path = utils.generate_pdf_report(
                        profile, 
                        jd_title_input, 
                        scores, 
                        output_dir=os.path.join(current_dir, "outputs")
                    )
                    utils.save_ats_run(candidate_id, jd_title_input, scores, pdf_report_path)
                    
                    screen_results.append({
                        "profile": profile,
                        "scores": scores,
                        "report_path": pdf_report_path
                    })
                    
                except Exception as e:
                    st.error(f"Error processing candidate resume '{resume_file.name}': {e}")
            
            # Save RAG index changes
            rag_pipeline.save_index()
            
            if screen_results:
                st.success(f"Successfully processed {len(screen_results)} resumes!")
                st.session_state["last_screen_results"] = screen_results
                st.session_state["target_jd_title"] = jd_title_input
                st.session_state["target_jd_profile"] = jd_profile
                st.session_state["target_jd_text"] = jd_text
                
    # Show last run results if present in session state
    if "last_screen_results" in st.session_state:
        results = st.session_state["last_screen_results"]
        jd_title = st.session_state["target_jd_title"]
        jd_profile = st.session_state["target_jd_profile"]
        
        st.markdown("---")
        st.markdown(f"### Screening Results & Analysis for: **{jd_title}**")
        
        # Sort results by overall score descending
        results = sorted(results, key=lambda x: x["scores"]["overall_score"], reverse=True)
        
        # Setup selection dropdown for individual candidate details
        candidate_names = [r["profile"]["name"] for r in results]
        selected_cand_name = st.selectbox("Select Candidate to View Detailed Analysis", candidate_names)
        
        # Find matching results dict
        selected_res = next(r for r in results if r["profile"]["name"] == selected_cand_name)
        prof = selected_res["profile"]
        scores = selected_res["scores"]
        report_path = selected_res["report_path"]
        
        # Grid splits for visual metrics and charts
        g1, g2 = st.columns([1, 2])
        
        with g1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown(f"<h3 style='text-align: center;'>{prof['name']}</h3>", unsafe_allow_html=True)
            st.write(f"**Email:** {prof.get('email', 'N/A')}")
            st.write(f"**Phone:** {prof.get('phone', 'N/A')}")
            st.write(f"**Experience:** {prof.get('experience_years', 0.0)} Years")
            
            # Plotly Indicator Gauge for Overall Score
            overall = scores["overall_score"]
            if overall >= 80:
                color = "#2e7d32"
            elif overall >= 60:
                color = "#ef6c00"
            else:
                color = "#c62828"
                
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = overall,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Overall ATS Compatibility", 'font': {'size': 16}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': color},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 60], 'color': '#ffebee'},
                        {'range': [60, 80], 'color': '#fff3e0'},
                        {'range': [80, 100], 'color': '#e8f5e9'}
                    ],
                }
            ))
            fig_gauge.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Download PDF Report button
            if os.path.exists(report_path):
                with open(report_path, "rb") as f:
                    pdf_data = f.read()
                st.download_button(
                    label="📥 Download Detailed Candidate Report (PDF)",
                    data=pdf_data,
                    file_name=os.path.basename(report_path),
                    mime="application/pdf",
                    use_container_width=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with g2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.subheader("ATS Score Components Breakdown")
            
            # Plot horizontal bars of the score elements
            df_scores = pd.DataFrame({
                "Category": ["Skill Match", "Experience Relevance", "Keyword Optimization", "Education Relevance"],
                "Score": [
                    scores["skill_match_score"],
                    scores["experience_relevance_score"],
                    scores["keyword_optimization_score"],
                    scores["education_relevance_score"]
                ]
            })
            
            fig_bars = px.bar(
                df_scores,
                x="Score",
                y="Category",
                orientation="h",
                text="Score",
                color="Score",
                color_continuous_scale="Greens",
                range_x=[0, 100]
            )
            fig_bars.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=230)
            st.plotly_chart(fig_bars, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Skill Gap Analysis & Keyword optimization details
        col_gap, col_keys = st.columns(2)
        
        with col_gap:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.subheader("🎯 Skill Gap Analysis")
            
            matched_skills = scores["skill_details"]["matched_skills"]
            missing_skills = scores["skill_details"]["missing_skills"]
            
            st.write("**Matched Skills:**")
            if matched_skills:
                for s in matched_skills:
                    st.markdown(f"<span class='tag'>{s}</span>", unsafe_allow_html=True)
            else:
                st.write("No matching tech skills detected.")
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.write("**Missing Technical Skills (Identified in JD but missing in Resume):**")
            if missing_skills:
                for s in missing_skills:
                    st.markdown(f"<span class='missing-tag'>{s}</span>", unsafe_allow_html=True)
            else:
                st.success("Perfect skill match! No missing skills detected.")
                
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_keys:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.subheader("🔑 Keyword Match & Improvement Tips")
            
            matched_kw = scores["keyword_details"]["matched_keywords"]
            missing_kw = scores["keyword_details"]["missing_keywords"]
            
            st.write(f"**Matched Keywords ({len(matched_kw)}):** {', '.join(matched_kw) if matched_kw else 'None'}")
            st.write(f"**Missing Keywords ({len(missing_kw)}):** {', '.join(missing_kw) if missing_kw else 'None'}")
            
            st.markdown("---")
            st.markdown("**ATS Optimization Recommendations:**")
            if missing_kw:
                st.info(f"💡 Try incorporating keywords like: **{', '.join(missing_kw[:4])}** naturally into descriptions of your work experience.")
            st.markdown("✔️ **Format suggestions:** Ensure layout is clean, avoid graphic tables/infographics which confuse parser standard crawlers, and use clear standard headers (Experience, Education, Skills).")
            st.markdown("</div>", unsafe_allow_html=True)

# 3. AI RECRUITER CHATBOT
elif menu == "💬 AI Recruiter Chatbot":
    st.markdown("<h1 class='main-title'>AI Recruiter Chatbot</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Search candidates semantically and query profiles interactively using local RAG.</p>", unsafe_allow_html=True)
    
    if not candidates:
        st.info("Upload resumes first under the screener to populate the vector search database.")
    else:
        st.write("Ask natural recruiting questions like: *'Who has Docker and Python experience?'* or *'Summarize Alice's cloud credentials.'*")
        
        # Chat history state initialization
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []
            
        # Display chat logs
        for role, text in st.session_state["chat_history"]:
            with st.chat_message(role):
                st.write(text)
                
        user_query = st.chat_input("Query candidates...")
        if user_query:
            with st.chat_message("user"):
                st.write(user_query)
                st.session_state["chat_history"].append(("user", user_query))
                
            with st.spinner("Retrieving candidate context & reasoning..."):
                response = rag_pipeline.query_chatbot(user_query, api_key=api_key)
                
            with st.chat_message("assistant"):
                st.write(response)
                st.session_state["chat_history"].append(("assistant", response))
                
        # Option to clear logs
        if st.button("Clear Chat Logs", key="clear_chat"):
            st.session_state["chat_history"] = []
            st.rerun()

# 4. CUSTOM INTERVIEW PLANNER
elif menu == "📝 Custom Interview Planner":
    st.markdown("<h1 class='main-title'>Interview Question Generator</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Generate custom behavioral (STAR), HR, and technical question sets based on candidate credentials.</p>", unsafe_allow_html=True)
    
    if not candidates:
        st.info("Upload candidate resumes first to generate tailored interview questions.")
    else:
        # Load resumes
        c_names = [c["name"] for c in candidates]
        sel_c_name = st.selectbox("Select Candidate to Interview", c_names, key="int_c_sel")
        sel_cand = next(c for c in candidates if c["name"] == sel_c_name)
        
        # Target position specifications
        pos_title = st.text_input("Target Position Title", "Senior Developer", key="int_pos")
        req_skills_str = st.text_input("Key Job Skills Required (comma separated)", "Python, SQL, AWS, Docker", key="int_skills")
        req_skills = [s.strip() for s in req_skills_str.split(",")]
        
        mock_jd_profile = {
            "skills": req_skills,
            "experience_years": float(sel_cand.get("experience_years", 3.0))
        }
        
        if st.button("🎲 Generate Tailored Interview Questionnaire"):
            with st.spinner("Formatting question sheet..."):
                # Call generator
                q_list = interview_gen.generate_questions(sel_cand, mock_jd_profile, api_key=api_key)
                st.session_state["generated_questions"] = q_list
                st.session_state["last_interviewee"] = sel_c_name
                
        # Display questions if stored
        if "generated_questions" in st.session_state and st.session_state.get("last_interviewee") == sel_c_name:
            q_list = st.session_state["generated_questions"]
            
            for idx, q in enumerate(q_list):
                with st.expander(f"Question {idx+1}: {q.get('question')} ({q.get('category')} - {q.get('difficulty')})"):
                    st.markdown(f"**Expected Candidate Answer:** {q.get('expected_answer')}")
                    st.markdown(f"**Evaluator Tip / Cues:** *{q.get('evaluator_tip')}*")
            
            # Export CSV options
            df_q = pd.DataFrame(q_list)
            csv_data = df_q.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Questionnaire Sheet (CSV)",
                data=csv_data,
                file_name=f"{sel_c_name.lower().replace(' ', '_')}_interview_questions.csv",
                mime="text/csv",
                use_container_width=True
            )

# 5. ADVANCED HIRING TOOLS
elif menu == "✨ Advanced Hiring Tools":
    st.markdown("<h1 class='main-title'>Advanced Recruitment Enhancements</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Unlock personality analysis, fraud detection systems, voice interviews, and LinkedIn analyzer mocks.</p>", unsafe_allow_html=True)
    
    if not candidates:
        st.info("Upload resumes first under the screener to test advanced tools.")
    else:
        # Load resumes
        c_names = [c["name"] for c in candidates]
        sel_c_name = st.selectbox("Select Candidate to Evaluate", c_names, key="adv_c_sel")
        sel_cand = next(c for c in candidates if c["name"] == sel_c_name)
        
        # Tabs for advanced systems
        t_personality, t_fraud, t_email, t_linkedin, t_voice = st.tabs([
            "🧠 Personality Analysis",
            "🛡️ Fraud Detector",
            "📧 Outreach Emailer",
            "🔗 LinkedIn optimization",
            "🎙️ Voice Interview Simulator"
        ])
        
        with t_personality:
            st.markdown("### Simulated Personality Dimensions (OCEAN Model)")
            st.write("Estimates candidate work style indicators mapped from action-verb analysis in the resume summary.")
            
            # Generate simulated personality scores
            scores_p = utils.simulate_personality_analysis(sel_cand.get("raw_text", ""))
            
            df_p = pd.DataFrame(list(scores_p.items()), columns=["Dimension", "Score (0-100)"])
            fig_p = px.polar_bar(
                df_p, 
                r="Score (0-100)", 
                theta="Dimension", 
                color="Score (0-100)",
                color_continuous_scale="Reds"
            )
            fig_p.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_p, use_container_width=True)
            
        with t_fraud:
            st.markdown("### Fraud & Credibility Checking System")
            st.write("Cross-checks experience histories against graduation timelines, flag keyword stuffing, and identify duplicate templates.")
            
            fraud_results = utils.detect_resume_fraud(sel_cand.get("raw_text", ""), sel_cand)
            
            col_risk, col_details = st.columns([1, 2])
            with col_risk:
                risk_status = fraud_results["status"]
                score_pr = fraud_results["suspicious_score_percentage"]
                
                st.metric("Credibility Risk Status", risk_status)
                st.metric("Discrepancy Score", f"{score_pr}%")
                
                if risk_status == "Low Risk":
                    st.success("✔️ Credibility score verified. No overlapping milestones detected.")
                elif risk_status == "Medium Risk":
                    st.warning("⚠️ Minor data discrepancies flagged. Check details.")
                else:
                    st.error("🚨 High discrepancy risk. Review education dates and work timelines.")
                    
            with col_details:
                st.write("**Identified Flags:**")
                flags = fraud_results["fraud_flags"]
                if flags:
                    for f in flags:
                        st.markdown(f"- {f}")
                else:
                    st.write("- No inconsistencies detected.")
                    
        with t_email:
            st.markdown("### Automated Candidate Outreach Drafts")
            st.write("Generates customized email drafts depending on hiring recommendations.")
            
            # Check for missing skills if screening ran
            missing = []
            if "last_screen_results" in st.session_state:
                results_s = st.session_state["last_screen_results"]
                cand_res = next((r for r in results_s if r["profile"]["name"] == sel_c_name), None)
                if cand_res:
                    missing = cand_res["scores"]["skill_details"]["missing_skills"]
            
            emails = utils.generate_recruiter_email(sel_cand, "Software Engineer", 80.0, missing)
            
            col_int, col_rej = st.columns(2)
            with col_int:
                st.write("**Shortlist / Interview Email Draft:**")
                st.text_area("Interview Call", emails["interview_email"], height=280)
            with col_rej:
                st.write("**Polite Keep-On-File / Reject Email Draft:**")
                st.text_area("Reject Draft", emails["rejection_email"], height=280)
                
        with t_linkedin:
            st.markdown("### LinkedIn Optimization Analyzer")
            st.write("Parses LinkedIn profiles to evaluate profile strength and recommend matching improvements.")
            
            lk_url = st.text_input("Enter LinkedIn URL", f"https://www.linkedin.com/in/{sel_c_name.lower().replace(' ', '-')}")
            if st.button("Evaluate Profile Strength"):
                analysis_lk = utils.simulate_linkedin_analysis(lk_url)
                if analysis_lk["success"]:
                    col_lks, col_lkt = st.columns([1, 2])
                    with col_lks:
                        st.metric("Profile Optimization Score", f"{analysis_lk['profile_optimization_score']}%")
                        st.write(f"**Headline:** {analysis_lk['headline']}")
                        st.write(f"**Network size:** {analysis_lk['connection_count']}")
                    with col_lkt:
                        st.write("**Profile Enhancements Suggested:**")
                        for sug in analysis_lk["suggestions"]:
                            st.write(f"- {sug}")
                        st.write(f"**Extracted LinkedIn Skills:** {', '.join(analysis_lk['extracted_skills'])}")
                else:
                    st.error(analysis_lk["error"])
                    
        with t_voice:
            st.markdown("### Interactive Voice Response Simulation")
            st.write("Simulates transcription of candidate speech inputs during automated screening loops.")
            
            if "generated_questions" not in st.session_state:
                st.info("Please generate interview questions in the **Interview Planner** tab first to load questions here.")
            else:
                qs = st.session_state["generated_questions"]
                voice_data = utils.simulate_voice_responses(qs)
                
                for idx, v in enumerate(voice_data):
                    st.markdown(f"**Interviewer Question {idx+1}:** *{v['question']}*")
                    # Simulating candidate audio response player
                    st.audio(np.sin(2 * np.pi * 440 * np.linspace(0, 1, 12000)), sample_rate=12000)
                    st.markdown(f"**Transcribed Speech Text:** '{v['simulated_candidate_speech']}'")
                    st.caption(f"Speech Transcription Confidence: {v['transcription_confidence']}%")
                    st.markdown("---")

# 6. HISTORY & ADMIN PANEL
elif menu == "⚙️ History & Admin Panel":
    st.markdown("<h1 class='main-title'>Admin Panel & Logs</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Search, delete, and download raw databases or CSV data tables.</p>", unsafe_allow_html=True)
    
    # Simple search bar for SQLite database
    search_q = st.text_input("🔍 Search Database (matches names, emails, and skill text)", "")
    
    if search_q:
        db_candidates = utils.search_candidates_db(search_q)
    else:
        db_candidates = utils.get_candidates_list()
        
    if not db_candidates:
        st.write("No candidate records found matching the search criteria.")
    else:
        st.markdown(f"**Showing {len(db_candidates)} candidate records:**")
        
        # Grid list of candidates
        for c in db_candidates:
            with st.container():
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                col_c1, col_c2 = st.columns([4, 1])
                with col_c1:
                    st.markdown(f"#### {c['name']}")
                    st.write(f"**Email:** {c['email']}  |  **Phone:** {c['phone']}")
                    st.write(f"**Skills:** {', '.join(c['skills'])}")
                    st.write(f"**Years of Exp:** {c['experience_years']}  |  **Filename:** {c['cv_filename']}  |  **Uploaded:** {c['upload_timestamp']}")
                with col_c2:
                    if st.button("🗑️ Delete", key=f"del_{c['candidate_id']}", use_container_width=True):
                        if utils.delete_candidate_from_db(c["candidate_id"]):
                            st.success(f"Deleted {c['name']}.")
                            st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
                
        # Export CSV of all candidates
        df_export = pd.DataFrame(db_candidates)
        # Drop columns not suitable for CSV
        df_export_cleaned = df_export.drop(columns=["raw_text"], errors="ignore")
        csv_bytes = df_export_cleaned.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="📥 Export Candidate Database Schema (CSV)",
            data=csv_bytes,
            file_name="candidate_records_history.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # Admin Wipe DB action
        st.markdown("---")
        st.subheader("Danger Zone")
        if st.button("⚠️ Clear Entire Vector Database & Candidate History"):
            utils.init_db(os.path.join(current_dir, "candidates_history.db"))
            # Wipe SQLite tables
            conn = sqlite3.connect(os.path.join(current_dir, "candidates_history.db"))
            c = conn.cursor()
            c.execute("DROP TABLE IF EXISTS candidates")
            c.execute("DROP TABLE IF EXISTS ats_results")
            conn.commit()
            conn.close()
            # Clear vector DB physical files
            rag_pipeline.clear_database()
            # Reinit DB
            utils.init_db(os.path.join(current_dir, "candidates_history.db"))
            st.success("System database reset complete!")
            st.rerun()
