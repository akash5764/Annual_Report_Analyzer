# api_server.py

import os
import sys
from typing import List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from tools_layer.report_tools import tool_process_pdf, tool_answer_question

ENV_PATH = os.path.join(PROJECT_ROOT, "api_key.env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

app = FastAPI(title="Annual Report Analyzer API")

# ---------- Pydantic models ----------

class ProcessPdfRequest(BaseModel):
    pdf_path: str
    llm_provider: str = "groq"


class ProcessPdfResponse(BaseModel):
    summary: str
    performance_commentary: str
    kpis: Dict[str, Any]
    fin_tables: Dict[str, Any]


class QARequest(BaseModel):
    question: str
    chunks: List[str]
    llm_provider: str = "groq"


class QAResponse(BaseModel):
    question: str
    answer: str


# ---------- HTTP endpoints wrapping your tools ----------

@app.post("/process_pdf", response_model=ProcessPdfResponse, operation_id="process_pdf")
def process_pdf(req: ProcessPdfRequest):
    result = tool_process_pdf(req.pdf_path, llm_provider=req.llm_provider)
    return ProcessPdfResponse(
        summary=result.get("summary", ""),
        performance_commentary=result.get("performance_commentary", ""),
        kpis=result.get("kpis", {}),
        fin_tables=result.get("fin_tables", {}),
    )


@app.post("/answer_question", response_model=QAResponse, operation_id="answer_question")
def answer_question(req: QARequest):
    qa = tool_answer_question(
        question=req.question,
        chunks=req.chunks,
        llm_provider=req.llm_provider,
    )
    return QAResponse(question=qa["question"], answer=qa["answer"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
