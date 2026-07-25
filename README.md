# EgyptAir Conditions of Carriage AI Assistant (RAG)

An enterprise-grade, retrieval-augmented generation (RAG) system designed to serve as an intelligent AI Assistant for EgyptAir passengers. The application allows users to query complex transport rules, ticket refunds, baggage policies, passenger rights, and carriage restrictions in natural language and receive context-grounded answers accompanied by page citations.

---

## ✈️ Project Overview
This project redesigns the Conditions of Carriage query pipeline into a premium commercial AI Assistant inspired by ChatGPT, Perplexity AI, and EgyptAir's official website. It implements a production-quality, modular, and fully explainable 8-stage hybrid search RAG pipeline.

### Core Features
- **EgyptAir Brand Identity**: Styled with primary deep blue (`#0B3A6E`), tech blue (`#4BA3FF`), and accent orange (`#FF8C42`) colorways.
- **Hybrid Search Architecture**: Integrates Sparse BM25 lexical search and Dense Cosine Similarity vector search.
- **Top Metrics Dashboard**: Real-time feedback showing retrieved chunks, target LLM model, API execution latency, and maximum search similarity.
- **Visual Citations**: Redesigned source cards indicating Page, Chunk ID, and similarity match percentage, wrapping source content inside isolated cards.
- **Interactive Quick Prompts**: Custom sidebar links to populate and automatically execute sample carriage questions.
- **Cloud-Ready Entrypoint**: Pre-configured SQLite hooks for seamless deployment to Streamlit Sharing Cloud.

---

## 🗂️ Project Structure & RAG Pipeline

The RAG application follows a modular, stage-by-stage architecture:

```
ConditionsOfCarriage_RAG/
│
├── data/
│   └── ConditionsOfCarriage.pdf        # Target legal policy document
│
├── assets/
│   ├── style.css                      # Premium stylesheet and design overrides
│   └── images/                        # Branding and icon assets
│       ├── airline_logo.png
│       ├── airplane.png
│       ├── travel_banner.jpg
│       ├── chatbot_avatar.png
│       ├── boarding_pass.png
│       ├── suitcase.png
│       └── favicon.png
│
├── chroma_db/                         # Persistent vector database directory (git-ignored)
├── cache/                             # Local sentence transformer caching (git-ignored)
├── logs/                              # Execution logs directory (git-ignored)
│
├── 01_documents.py                    # Stage 1: Document PDF loading and metadata extraction
├── 02_preprocessing.py                # Stage 2: Text tokenization and preprocessing
├── 03_chunking.py                     # Stage 3: Sliding window chunk building
├── 04_vector_representation.py        # Stage 4: Dense embeddings generation and Hybrid Search
├── 05_create_chroma_store.py          # Stage 5: Persistent ChromaDB collection database setup
├── 06_retrieve_context.py             # Stage 6: Vector similarity search context retrieval
├── 07_prompting.py                    # Stage 7: Prompt generation & OpenRouter GPT-OSS completion
├── streamlit_app.py                   # Stage 8: Redesigned premium presentation frontend
│
├── requirements.txt                   # Project package dependencies
├── .gitignore                         # Local caches and secrets exclude rules
├── .env.example                       # Reference environment variables layout
└── README.md                          # Project documentation guide
```

---

## 🛠️ Technologies Used
- **Backend RAG Core**: Python 3.x
- **PDF Extraction**: `pypdf`
- **NLP Preprocessing**: `nltk`
- **Dense Embedding Model**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Lexical Search Ranking**: `rank-bm25`
- **Vector Database**: `chromadb`
- **API Completion Layer**: `requests` interfacing with OpenRouter (GPT-OSS-20B-Free model)
- **Frontend Presentation**: Streamlit & Vanilla CSS

---

## 🚀 Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ConditionsOfCarriage_RAG.git
cd ConditionsOfCarriage_RAG
```

### 2. Set Up a Virtual Environment
Create and activate a virtual environment:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all package dependencies via `pip`:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory by copying the example template:
```bash
cp .env.example .env
```
Open `.env` and fill in your OpenRouter API Key:
```env
OPENROUTER_API_KEY=sk-or-v1-your-actual-api-key-here
```

### 5. Build the Vector Store
Execute the Chroma database creation script. This loads the PDF file, processes it, creates the vector embeddings, and stores them locally:
```bash
python 05_create_chroma_store.py
```

### 6. Run the Application Locally
Launch the redesigned Streamlit frontend:
```bash
streamlit run streamlit_app.py
```

---

## ☁️ Streamlit Cloud Deployment

This repository is optimized for deployment to **Streamlit Sharing Cloud**:

1. **Commit and Push**: Push the codebase to your public GitHub repository. Ensure `.env`, `chroma_db/`, `__pycache__/`, and `cache/` are omitted (already covered by `.gitignore`).
2. **Launch App**: In the Streamlit Cloud Dashboard, create a new app and link your repository, selecting `streamlit_app.py` as the entrypoint.
3. **Configure Secrets**: In the App Settings panel, navigate to **Secrets** and add your OpenRouter token as an environment variable:
   ```toml
   OPENROUTER_API_KEY = "sk-or-v1-your-actual-api-key-here"
   ```
4. **SQLite Patching**: The application includes a fallback swap block utilizing `pysqlite3-binary` to automatically upgrade Streamlit Cloud's internal SQLite libraries, preventing database operational errors on launch.

---

## 💡 Example Questions

Test the assistant's performance and grounded responses using these standard passenger inquiries:
- **Baggage Allowances**: *What baggage is allowed?*
- **Refunds**: *How do I obtain a refund?*
- **Dangerous Goods**: *Can I carry firearms?*
- **Animals**: *Can I travel with pets?*
- **Prohibited Luggage**: *What items are prohibited?*

---

## 🖼️ App Mockup / Screenshots
*(A placeholder for embedding screenshots of the final EgyptAir branded UI)*

![EgyptAir Assistant Mockup](assets/images/travel_banner.jpg)

---

## 👤 Author
- **Senior full Stack Engineer & UI Architect**
- University RAG Project Submission - 2026
