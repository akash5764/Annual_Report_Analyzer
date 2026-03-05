# 📊 Agentic Annual Report Analyzer

An **end-to-end Agentic AI system** that automatically analyzes **annual report PDFs**, extracts **financial KPIs**, generates **executive summaries**, enables **RAG-powered question answering**, and visualizes insights through **interactive dashboards**.

Built using **CrewAI multi-agent orchestration, FastAPI APIs, Streamlit dashboards, and financial LLMs (Groq / FinGPT).**

---

# 🚀 Project Overview

Financial analysts spend hours reading annual reports to extract key insights.

This project automates that process using **AI agents + RAG pipelines**.

The system can:

• Ingest annual report PDFs  
• Extract financial KPIs automatically  
• Generate executive summaries  
• Build semantic search over report text  
• Answer financial questions using RAG  
• Generate interactive dashboards  

---

# 🧠 System Architecture

```
PDF Upload
    │
    ▼
PDF Processing Tool
(PyMuPDF / pdfplumber)
    │
    ▼
Text Cleaning + Smart Chunking
    │
    ▼
FAISS Vector Index
(SentenceTransformer embeddings)
    │
    ▼
CrewAI Multi-Agent System
    │
 ┌───────────────┬───────────────┐
 ▼               ▼
PDF Analyst      QA Specialist
(KPI extraction) (RAG answers)
    │
    ▼
FinGPT / Groq LLM
    │
    ▼
Structured Output
(summary + KPIs + tables)
    │
    ▼
Streamlit Dashboard
(visual analytics)
```

---

# 🧩 Key Features

## 🤖 Agentic AI System
Uses **CrewAI multi-agent orchestration**:

### Agent 1 — PDF Financial Analyst
Responsibilities:

• Process annual report PDFs  
• Extract KPIs  
• Extract financial tables  
• Generate executive summaries  

### Agent 2 — Annual Report QA Specialist
Responsibilities:

• Perform RAG search on report chunks  
• Answer financial questions  
• Provide numeric explanations  

---

# 📄 PDF Processing Pipeline

1️⃣ Extract text from PDF  
2️⃣ Clean and normalize text  
3️⃣ Smart chunking (512 token chunks)  
4️⃣ Build FAISS vector index  
5️⃣ Extract KPIs using regex + LLM  
6️⃣ Extract financial tables  
7️⃣ Generate financial interpretation  

---

# 📊 Extracted Financial KPIs

The system automatically extracts:

• Revenue  
• Net Income  
• Total Assets  
• Liabilities  
• Equity  
• ROE  
• ROA  
• Profit Margins  

Example output:

```json
{
  "Revenue": 31838000000,
  "ProfitAfterTax": 2450000000,
  "ROE": 0.152,
  "ROA": 0.081
}
```

---

# 📈 Interactive Dashboards

Streamlit generates **10+ financial visualizations**:

• KPI bar charts  
• Profit margin pie chart  
• Income statement trends  
• Segment revenue breakdown  
• Geography revenue analysis  
• Capital structure visualization  
• Time-series financial trends  

Built using **Plotly**.

---

# ❓ RAG Question Answering

Users can ask questions like:

```
How did profit change compared to last year?
```

The system:

1️⃣ Performs semantic search over report chunks  
2️⃣ Retrieves relevant sections  
3️⃣ Sends context to LLM  
4️⃣ Generates structured answer  

Example output:

```
• Net profit increased by 12% YoY.
• Revenue growth was 10%.
• Operating margin improved from 18% to 20%.
```

---

# ⚙️ Technology Stack

### AI / ML

• CrewAI (multi-agent orchestration)  
• SentenceTransformers  
• FAISS vector search  
• Groq LLM (Llama 3.1)  
• FinGPT financial language model  

### Backend

• FastAPI  
• Python  

### Frontend

• Streamlit  

### Data Processing

• pdfplumber  
• pandas  
• numpy  

### Visualization

• Plotly  

---

# 📂 Project Structure

```
annual_report_analyzer/

agents/
    crew_agents.py
    visualization_agent.py

tools_layer/
    report_tools.py

core/
    llm_utils.py
    tools.py

api_server.py
streamlit_app.py
run_crew.py

tmp/
data/

requirements.txt
api_key.env
README.md
.gitignore
```

---

# ⚡ Installation

## 1️⃣ Clone repository

```
git clone https://github.com/yourusername/annual-report-analyzer.git
cd annual-report-analyzer
```

---

## 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## 3️⃣ Add API key

Create file:

```
api_key.env
```

Add:

```
GROQ_API_KEY=your_api_key_here
```

---

# ▶️ Run the Project

## Run Streamlit Dashboard

```
streamlit run streamlit_app.py
```

---

## Run FastAPI Server

```
python api_server.py
```

API will run at:

```
http://127.0.0.1:8000
```

Endpoints:

```
POST /process_pdf
POST /answer_question
```

---

# 📊 Demo Workflow

1️⃣ Upload an annual report PDF  
2️⃣ Click **Process Document**  
3️⃣ Extract KPIs and financial tables  
4️⃣ Explore dashboards  
5️⃣ Ask financial questions  

---

# 💼 Resume Highlights

• Built **Agentic AI financial analysis system using CrewAI**  
• Implemented **RAG pipeline using FAISS + SentenceTransformers**  
• Developed **multi-agent orchestration for document intelligence**  
• Integrated **Groq LLM + FinGPT financial models**  
• Created **interactive dashboards with Plotly + Streamlit**  
• Built **FastAPI microservice for production deployment**

---

# 🎯 Applications

• Financial analysis automation  
• Portfolio research  
• Investment report analysis  
• Business intelligence systems  
• Document intelligence platforms  

---

# 👨‍💻 Author

**Akashchand Rajput**  
AI & Data Science Engineer  

Projects:

• Agentic Annual Report Analyzer  
• Retail Demand Forecasting System  

---

# ⭐ Future Improvements

• Support for multi-PDF analysis  
• Financial trend prediction  
• Auto-comparison of companies  
• Cloud deployment (AWS / Docker)