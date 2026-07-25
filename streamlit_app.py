"""
streamlit_app.py
================

File Purpose:
-------------
Redesigned premium commercial Airline AI Assistant presentation layer for the 
EgyptAir Conditions of Carriage RAG Assistant using Streamlit and custom CSS styling.

RAG Pipeline Role:
------------------
Stage 8 of the RAG System (Streamlit UI Application).
"""

# Swap sqlite3 with pysqlite3 for Streamlit Cloud deployment compatibility
import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import base64
from importlib import import_module
import os
import sys
import time
import streamlit as st

# Import generate_answer from Milestone 7
prompting_module = import_module("07_prompting")
generate_answer = prompting_module.generate_answer

# Helper to locate images gracefully (supports single and double extensions on disk)
def get_image_path(base_name: str) -> str:
    path = os.path.join("assets", "images", base_name)
    if os.path.exists(path):
        return path
    
    # Check for double extension fallback
    ext = os.path.splitext(base_name)[1]
    double_path = path + ext
    if os.path.exists(double_path):
        return double_path
        
    return path

# Helper to read image as Base64 for inline custom HTML/CSS rendering
def get_base64_image(image_path: str) -> str:
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception:
        return ""

# Page Configuration
favicon_path = get_image_path("favicon.png")
st.set_page_config(
    page_title="EgyptAir AI Assistant",
    page_icon=favicon_path if os.path.exists(favicon_path) else "✈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Load and inject custom CSS stylesheet
css_path = "assets/style.css"
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize Session States
if "main_question_input" not in st.session_state:
    st.session_state.main_question_input = ""

if "trigger_search" not in st.session_state:
    st.session_state.trigger_search = False

if "metrics" not in st.session_state:
    st.session_state.metrics = {
        "chunks": 0,
        "model": "GPT OSS (20B)",
        "time": "0.00s",
        "similarity": "0.00%"
    }

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Callback trigger for sidebar sample questions
def ask_sample(question_text: str):
    st.session_state.main_question_input = question_text
    st.session_state.trigger_search = True


# ==============================================================================
# SIDEBAR
# ==============================================================================
logo_path = get_image_path("airline_logo.png")
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, use_container_width=True)

st.sidebar.markdown("### ℹ️ About Assistant")
st.sidebar.write(
    "EgyptAir AI Assistant provides answers based strictly on "
    "the official Conditions of Carriage policies. Built for management preview."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Sample Questions")

# Sidebar questions layout with icons
suitcase_path = get_image_path("suitcase.png")
pass_path = get_image_path("boarding_pass.png")

# Q1: What baggage is allowed?
col_img, col_btn = st.sidebar.columns([1, 4])
with col_img:
    if os.path.exists(suitcase_path):
        st.image(suitcase_path, width=28)
with col_btn:
    if st.button("What baggage is allowed?", key="q_baggage", use_container_width=True):
        ask_sample("What baggage is allowed?")
        st.rerun()

# Q2: How do I obtain a refund?
col_img, col_btn = st.sidebar.columns([1, 4])
with col_img:
    if os.path.exists(pass_path):
        st.image(pass_path, width=28)
with col_btn:
    if st.button("How do I obtain a refund?", key="q_refund", use_container_width=True):
        ask_sample("How do I obtain a refund?")
        st.rerun()

# Q3: Can I carry firearms?
col_img, col_btn = st.sidebar.columns([1, 4])
with col_img:
    if os.path.exists(suitcase_path):
        st.image(suitcase_path, width=28)
with col_btn:
    if st.button("Can I carry firearms?", key="q_firearms", use_container_width=True):
        ask_sample("Can I carry firearms?")
        st.rerun()

# Q4: Can I travel with pets?
col_img, col_btn = st.sidebar.columns([1, 4])
with col_img:
    if os.path.exists(suitcase_path):
        st.image(suitcase_path, width=28)
with col_btn:
    if st.button("Can I travel with pets?", key="q_pets", use_container_width=True):
        ask_sample("Can I travel with pets?")
        st.rerun()

# Q5: What items are prohibited?
col_img, col_btn = st.sidebar.columns([1, 4])
with col_img:
    if os.path.exists(suitcase_path):
        st.image(suitcase_path, width=28)
with col_btn:
    if st.button("What items are prohibited?", key="q_prohibited", use_container_width=True):
        ask_sample("What items are prohibited?")
        st.rerun()


# ==============================================================================
# MAIN LAYOUT
# ==============================================================================

# Header Section
col_header_logo, col_header_title, col_header_plane = st.columns([1.5, 9, 1.5])
with col_header_logo:
    logo_header_path = get_image_path("airline_logo.png")
    if os.path.exists(logo_header_path):
        st.image(logo_header_path, width=100)
with col_header_title:
    st.markdown(
        "<h1 style='margin:0; color:#0B3A6E; font-size:2.2rem; font-weight:800; line-height:1.2;'>"
        "EgyptAir AI Assistant</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='margin:0; color:#718096; font-size:1rem; font-weight:500;'>"
        "Conditions of Carriage Intelligent Assistant</p>",
        unsafe_allow_html=True
    )
with col_header_plane:
    plane_path = get_image_path("airplane.png")
    if os.path.exists(plane_path):
        st.image(plane_path, width=55)

st.markdown("<div style='margin-bottom: 25px;'></div>", unsafe_allow_html=True)

# Hero Section
banner_path = get_image_path("travel_banner.jpg")
banner_b64 = get_base64_image(banner_path)
st.markdown(f"""
<div class="hero-banner" style="background-image: linear-gradient(rgba(11, 58, 110, 0.75), rgba(11, 58, 110, 0.75)), url('data:image/jpeg;base64,{banner_b64}');">
    <h1>✈ EgyptAir AI Assistant</h1>
    <p>Conditions of Carriage Intelligent Assistant</p>
</div>
""", unsafe_allow_html=True)

# Top Metrics Row (Metrics Dashboard)
st.markdown(f"""
<div class="metrics-grid">
    <div class="metric-card">
        <div class="metric-icon">📄</div>
        <div class="metric-details">
            <div class="metric-value">{st.session_state.metrics['chunks']}</div>
            <div class="metric-label">Retrieved Chunks</div>
        </div>
    </div>
    <div class="metric-card">
        <div class="metric-icon">🤖</div>
        <div class="metric-details">
            <div class="metric-value">{st.session_state.metrics['model']}</div>
            <div class="metric-label">Model Name</div>
        </div>
    </div>
    <div class="metric-card">
        <div class="metric-icon">⏱️</div>
        <div class="metric-details">
            <div class="metric-value">{st.session_state.metrics['time']}</div>
            <div class="metric-label">Execution Time</div>
        </div>
    </div>
    <div class="metric-card">
        <div class="metric-icon">🎯</div>
        <div class="metric-details">
            <div class="metric-value">{st.session_state.metrics['similarity']}</div>
            <div class="metric-label">Maximum Similarity</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# Question Input Card
st.markdown('<div class="question-container">', unsafe_allow_html=True)

question_input = st.text_area(
    "Ask anything about EgyptAir Conditions of Carriage...",
    placeholder="Ask anything about EgyptAir Conditions of Carriage...",
    height=120,
    key="main_question_input",
    label_visibility="collapsed"
)

col_spacer, col_btn = st.columns([3.2, 0.8])
with col_btn:
    ask_clicked = st.button("✈ Ask AI", type="primary", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)


# Processing logic triggered by manual click or sidebar questions
execute_search = ask_clicked or st.session_state.trigger_search

if execute_search:
    st.session_state.trigger_search = False  # Reset sample question trigger
    query_text = st.session_state.main_question_input.strip()

    if not query_text:
        st.warning("Please enter a valid question before asking.")
    else:
        try:
            # Sequential spinner loading UI
            status_container = st.empty()
            
            with status_container.container():
                st.info("🔍 Searching document...")
            time.sleep(0.4)
            
            with status_container.container():
                st.info("📄 Retrieving relevant context...")
            time.sleep(0.4)
            
            with status_container.container():
                st.info("🤖 Generating answer...")
            
            # Execute RAG query and measure response time
            start_time = time.time()
            result = generate_answer(query_text, k=4)
            response_time = time.time() - start_time
            
            with status_container.container():
                st.success("✅ Answer ready.")
            time.sleep(0.3)
            
            # Clear loading message
            status_container.empty()
            
            # Calculate similarity metrics
            sources = result.get("sources", [])
            scores = [src.get("score", 0.0) for src in sources]
            max_score = max(scores) if scores else 0.0
            
            # Update metrics state
            st.session_state.metrics = {
                "chunks": len(sources),
                "model": "GPT OSS (20B)",
                "time": f"{response_time:.2f}s",
                "similarity": f"{max_score * 100:.2f}%"
            }
            
            # Save query result
            st.session_state.last_result = result
            st.rerun()  # Rerun to update the metrics dashboard visually
            
        except RuntimeError as err:
            st.error(str(err))
        except Exception as err:
            st.error(f"An unexpected error occurred: {str(err)}")


# Display current answer if available
if st.session_state.last_result:
    res = st.session_state.last_result
    avatar_chat_path = get_image_path("chatbot_avatar.png")
    avatar_chat_b64 = get_base64_image(avatar_chat_path)
    
    # Answer Card
    st.markdown(f"""
    <div class="answer-container">
        <div class="answer-header">
            <img src="data:image/png;base64,{avatar_chat_b64}" width="42" height="42" alt="Avatar" />
            <h3>🤖 AI Answer</h3>
        </div>
        <div class="answer-body">
    """, unsafe_allow_html=True)
    
    st.markdown(res["answer"])
    
    st.markdown("""
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Redesigned Sources section
    st.markdown("<h3 style='color:#0B3A6E; margin-top:35px; font-weight:700;'>📚 Retrieved Sources</h3>", unsafe_allow_html=True)
    
    res_sources = res.get("sources", [])
    if not res_sources:
        st.info("No sources were retrieved for this query.")
    else:
        for idx, src in enumerate(res_sources, start=1):

            page_num = src.get("page_number", "N/A")
            score = src.get("score", 0.0)
            chunk_text = src.get("chunk_text", "")

            st.markdown(f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbe4f0;
                border-left:5px solid #0B3A6E;
                border-radius:10px;
                padding:18px;
                margin-bottom:15px;
            ">

            <h4 style="margin:0;color:#0B3A6E;">
            📄 Source {idx}
            </h4>

            <p>
            <b>Page:</b> {page_num}
            &nbsp;&nbsp;&nbsp;
            <b>Similarity:</b> {score:.4f}
            </p>

            <hr>

            <div style="line-height:1.7;">
            {chunk_text}
            </div>

            </div>
            """, unsafe_allow_html=True)


# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("""
<div class="app-footer">
    <p><strong>EgyptAir AI Assistant</strong></p>
    <p style="font-size: 0.8rem; margin-top: 5px;">
        Built with Python &nbsp;•&nbsp; Streamlit &nbsp;•&nbsp; Sentence Transformers &nbsp;•&nbsp; OpenRouter &nbsp;•&nbsp; GPT OSS
    </p>
</div>
""", unsafe_allow_html=True)
