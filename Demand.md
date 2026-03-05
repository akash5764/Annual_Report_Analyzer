# CrewAI Retail Demand Prediction & Annual Report Analyzer

**Project Date:** February 2026  
**Role:** AI/ML Engineer - Agentic Systems  
**Technologies:** CrewAI, Streamlit, FastAPI, FinGPT, Groq, SentenceTransformers, Plotly, Pandas  
**Deployment:** Local Streamlit App + API Server  
**Core Focus:** Multi-agent PDF analysis for financial KPIs, RAG-QA, dynamic dashboards [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/839d2cb9-224e-4e50-8915-7ebe65337195/streamlit_app.py)

## 📋 **Project Overview**

**Production-ready agentic AI system** for **annual report analysis** using **CrewAI orchestration**. 

**End-to-End Pipeline:**
```
PDF Upload → CrewAI Agents → Structured KPIs/Tables → RAG-QA → Interactive Dashboards
```

**Business Use Case:** Retail demand forecasting + financial reporting automation for portfolio managers/analysts.

**Key Features:**
- **Multi-Agent Crew:** PDF Analyst + QA Specialist [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/853cc6b6-1fd3-454e-b381-deb025e164dc/crew_agents.py)
- **Dual LLM Support:** Groq (fast) + FinGPT (financial-tuned) [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/236a3450-8af6-4d03-8a52-8e6175bf0bea/report_tools.py)
- **RAG-Powered QA:** Semantic search over PDF chunks
- **Dynamic Visualizations:** 10+ Plotly charts (ROE/ROA, segments, geo) [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/dc7f08b3-b49e-4918-82a8-a216cfe2cf79/visualization_agent.py)
- **Streamlit UI:** Upload → Analyze → Dashboard → Query [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/839d2cb9-224e-4e50-8915-7ebe65337195/streamlit_app.py)

## 🏗️ **System Architecture**

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit     │───▶│   FastAPI API    │───▶│ CrewAI Agents   │
│   Dashboard     │    │   (api_server)   │    │                 │
│ [file:387]      │    │  [file:388]      │    │ • PDF Analyst   │
└─────────────────┘    └──────────────────┘    │ • QA Specialist │
                                               │ • Viz Agent     │
┌─────────────────┐                            │ [file:394,395]  │
│   run_crew.py   │◄───────────────────────────┤                 │
│ [file:391]      │                            └─────────────────┘
└─────────────────┘
         │
    ┌──────────────┐
    │   Tools      │
    │ • PDF Parse  │ [file:392]
    │ • KPI Extract│
    │ • RAG Index  │
    └──────────────┘
```

## 🛠️ **Core Components**

### **1. CrewAI Multi-Agent System ** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/853cc6b6-1fd3-454e-b381-deb025e164dc/crew_agents.py)
```python
# Key Agents
pdf_analyst_agent = Agent(
    name="PDF Financial Analyst",
    role="Extract KPIs/tables from annual reports",
    tools=[process_pdf_tool],
    goal="Structured JSON: summary, KPIs, tables, chunks"
)

qa_agent = Agent(
    name="Annual Report QA Specialist", 
    role="RAG-based Q&A over processed chunks",
    tools=[answer_question_tool]
)
```

**Crew Execution:**
```python
crew = Crew(
    agents=[pdf_analyst_agent, qa_agent],
    tasks=[process_task, qa_task],
    process=Process.sequential  # PDF first → QA second
)
result = crew.kickoff()  # Returns: summary, kpis, fintables, chunks
```

### **2. PDF Processing Pipeline ** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/236a3450-8af6-4d03-8a52-8e6175bf0bea/report_tools.py)
```
tool_process_pdf(pdf_path):
1. Extract raw text (PyMuPDF)
2. Clean + smart chunk (500-token chunks)
3. RAG Index (SentenceTransformers all-MiniLM-L6-v2)
4. Regex KPIs (Revenue ₹31,838 Cr → 31838000000)
5. FinGPT Summary + Table Extraction
6. Derive Ratios: ROE= PAT/Equity, ROA= PAT/Assets
7. Performance Interpretation
```

**Sample Output:**
```json
{
  "summary": "Tata Industries FY24-25: Revenue up 12%, PAT ₹2,450 Cr",
  "kpis": {"Revenue": 31838000000, "ROE": 15.2, "ROA": 8.1},
  "fintables": {"income_statement": [...], "segment_breakdown": [...]},
  "chunks": ["text1", "text2", ...]
}
```

### **3. Streamlit Dashboard ** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/839d2cb9-224e-4e50-8915-7ebe65337195/streamlit_app.py)
```
Tabs:
1. 📁 Upload PDF → Process → Store in session_state
2. 📊 KPIs + 10 Plotly Charts:
   - Revenue/Net Income metrics
   - Profit pie, Income stmt YoY
   - Segment revenue/margin bars
   - Geo revenue, Capital structure
   - Time series, Fallback numbers
3. ❓ RAG-QA: "How did profit change vs last year?"
```

**Dynamic Charts via VisualizationAgent:** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/dc7f08b3-b49e-4918-82a8-a216cfe2cf79/visualization_agent.py)
- `kpi_bar_chart()`: ROE/ROA/Revenue bars
- `profit_pie_chart()`: Margin distribution
- `segment_revenue_chart()`: Business units YoY
- `kpi_time_series_chart()`: Trends over periods

### **4. API & Tools Layer**
```
FastAPI Server [file:388]: /process_pdf, /ask_question
Tools [file:396]: PDF parsing, chunking, RAG
LLM Utils [file:397]: Groq/FinGPT wrappers
Config: api_key.env [file:390] (GROQ_API_KEY)
```

**Requirements:** [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/7cca74b1-4608-4e21-a650-491ee8126058/requirements.txt)
```
crewai, streamlit, fastapi, sentence-transformers, plotly, fingpt-llm, groq
```

## 📈 **Key Capabilities & Outputs**

### **Financial KPI Extraction**
```
Auto-detected: Revenue, PAT, Assets, Equity, ROE(15.2%), ROA(8.1%)
Fallback: Regex + LLM + Table ratios
```

### **RAG-Powered QA Examples**
```
Q: "Impact of inflation on margins FY24-25?"
A: • Gross margin down 2.3% to 42.1% (pg 45)
  • Input costs up 8% due to inflation
  • Interpretation: Pricing power offset 60% of cost pressure
```

### **Visualizations (10+ Charts)**
| Chart | Input | Purpose |
|-------|--------|---------|
| KPI Bar | kpis dict | ROE/Revenue overview  [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/dc7f08b3-b49e-4918-82a8-a216cfe2cf79/visualization_agent.py) |
| Profit Pie | kpis margins | Breakdown view |
| Segment Revenue | fintables | Business unit YoY |
| Income Statement | fintables | P&L trends |
| Geography Revenue | fintables | Regional split |
| Capital Structure | kpis | Assets/Liabs/Equity |

## 🚀 **Run Instructions**

```bash
# 1. Install deps
pip install -r requirements.txt [file:389]

# 2. Set API keys
cp api_key.env.example api_key.env  # Add GROQ_API_KEY [file:390]

# 3. Test CrewAI
python run_crew.py [file:391]

# 4. Launch Dashboard
streamlit run streamlit_app.py [file:387]
```

**Demo Flow:**
1. Upload `TataIndustriesAnnualReportFY2024-25.pdf`
2. Process → Get KPIs/tables
3. View dashboards
4. Ask: "Profit vs last year?" → RAG answer

## 💼 **Technical Highlights for Resume**

```
✅ **Agentic AI:** CrewAI sequential multi-agent (PDF → QA)
✅ **RAG Pipeline:** Custom chunking + SentenceTransformer index
✅ **LLM Orchestration:** Groq + FinGPT (financial domain)
✅ **Full-Stack:** Streamlit UI + FastAPI + Plotly dashboards
✅ **Financial NLP:** Regex KPI extraction + table parsing + ratios
✅ **Production-Ready:** .env config, error handling, session state
✅ **Scalable:** Tool-based architecture, modular agents/tools
```

**Keywords:** CrewAI Agents, RAG QA, Financial LLM (FinGPT), Streamlit Dashboard, PDF Analytics, Multi-Agent Orchestration, Semantic Search, Dynamic Plotly Viz

***

**Portfolio Value:** Complete end-to-end agentic AI demo for financial document automation. Deployable in 5 mins. GitHub-ready.

**Save as:** `CrewAI-Annual-Report-Analyzer.md` [ppl-ai-file-upload.s3.amazonaws](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/114403149/236a3450-8af6-4d03-8a52-8e6175bf0bea/report_tools.py)