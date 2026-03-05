# tools_layer/report_tools.py

import os
import re
from typing import Dict, Any

from core.tools import (
    extract_text_from_pdf,
    clean_text,
    smart_chunk_text,
    extract_financial_kpis,
    RAGIndex,
)
from core.llm_utils import get_fingpt_analyzer


def _derive_ratios_from_tables(fin_tables: dict) -> Dict[str, Any]:
    if not fin_tables:
        return {}

    income = fin_tables.get("income_statement") or []
    balance = fin_tables.get("balance_sheet") or []
    if not income or not balance:
        return {}

    def latest_by_period(rows):
        try:
            return sorted(rows, key=lambda x: str(x.get("period", "")))[-1]
        except Exception:
            return rows[-1]

    latest_inc = latest_by_period(income)
    latest_bal = latest_by_period(balance)

    def to_map(row):
        out = {}
        if "metric" in row and "value" in row:
            out[str(row["metric"]).lower()] = row["value"]
        for k, v in row.items():
            if isinstance(v, (int, float)):
                out[str(k).lower()] = v
        return out

    inc_map = to_map(latest_inc)
    bal_map = to_map(latest_bal)

    def pick(d, names):
        for n in names:
            if n in d:
                return d[n]
        return None

    rev = pick(
        inc_map,
        ["total income", "revenue from operations", "revenue", "gross revenue"],
    )
    pat = pick(
        inc_map,
        ["profit after tax", "profit for the year", "net profit", "profit"],
    )

    assets = pick(bal_map, ["total assets", "assets"])
    equity = pick(bal_map, ["total equity", "equity", "shareholders' funds"])

    ratios: Dict[str, Any] = {}
    try:
        if rev and pat:
            ratios["ProfitMargin"] = float(pat) / float(rev)
        if assets and pat:
            ratios["ROA"] = float(pat) / float(assets)
        if equity and pat:
            ratios["ROE"] = float(pat) / float(equity)
    except Exception:
        pass

    return ratios


def _fill_kpis_from_summary_text(summary_text: str, kpis: Dict[str, Any]) -> None:
    """
    Best-effort extraction of key numbers (like revenue) from the LLM summary text,
    and store them into kpis if missing. Does not overwrite existing numeric fields.
    """
    if not summary_text:
        return

    # Example pattern: "revenue of ` 31,838 crore" or "revenue of Rs. 31,838 crore"
    rev_match = re.search(
        r"revenue[^\d]*[`₹]?\s*([\d,]+)\s*(crore|cr|million|billion)?",
        summary_text,
        flags=re.IGNORECASE,
    )
    if rev_match and not isinstance(kpis.get("Revenue"), (int, float)):
        num_str = rev_match.group(1).replace(",", "")
        unit = (rev_match.group(2) or "").lower().strip()
        try:
            value = float(num_str)
            # If you want to keep units as-is (crore), just store the raw number
            # Optionally, you could scale based on `unit`
            kpis["Revenue"] = value
        except Exception:
            pass

    # You can later add similar logic for other KPIs (Capex, etc.) if needed.


def tool_process_pdf(pdf_path: str, llm_provider: str = "groq") -> Dict[str, Any]:
    """
    High-level tool:
    - Read PDF
    - Clean & chunk text
    - Build RAG index
    - Extract regex KPIs
    - FinGPT-style summary, KPIs, tables, ratios, interpretation
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    raw_text = extract_text_from_pdf(pdf_path)
    cleaned = clean_text(raw_text)
    chunks = smart_chunk_text(cleaned)

    rag_index = RAGIndex()
    rag_index.build(chunks)

    # Regex-based KPIs from raw text
    regex_kpis = extract_financial_kpis(cleaned)

    analyzer = get_fingpt_analyzer(llm_provider)

    # LLM summary and structured metrics/tables
    summary = analyzer.generate_summary(cleaned)
    llm_kpis = analyzer.extract_financial_metrics(cleaned)
    fin_tables = analyzer.extract_financial_tables(cleaned)

    # Ratios from tables
    ratio_kpis = _derive_ratios_from_tables(fin_tables)

    # Merge all KPI sources
    kpis: Dict[str, Any] = {}
    kpis.update(regex_kpis)
    kpis.update(ratio_kpis)
    kpis.update(llm_kpis)

    # Try to fill missing KPIs from free-text summary
    _fill_kpis_from_summary_text(summary, kpis)

    # Narrative interpretation from KPIs
    interpretation = analyzer.interpret_performance(kpis)

    return {
        "summary": summary,
        "performance_commentary": interpretation,
        "kpis": kpis,
        "fin_tables": fin_tables,
        "chunks": chunks,
        "text": cleaned,
    }


def tool_answer_question(
    question: str, chunks: list, llm_provider: str = "groq"
) -> Dict[str, Any]:
    """
    RAG-based Q&A tool using chunks returned by tool_process_pdf.
    """
    rag_index = RAGIndex()
    rag_index.build(chunks)

    analyzer = get_fingpt_analyzer(llm_provider)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q_emb = model.encode([question], convert_to_numpy=True)
    D, I = rag_index.index.search(q_emb, 3)
    retrieved = [rag_index.documents[i] for i in I[0]]

    context = "\n\n---\n\n".join(retrieved)
    max_chars = 8000
    if len(context) > max_chars:
        context = context[:max_chars]

    prompt = (
        "You are an expert financial analyst answering questions about an annual report.\n"
        "Use ONLY the context below. Answer in 6–10 bullet points with:\n"
        "- A clear direct answer to the question.\n"
        "- Key names, positions, numbers, units and dates where available.\n"
        "- Any relevant additional details from the context (not just a one-line summary).\n"
        "After the bullet points, add 1–2 short sentences of overall interpretation.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )

    answer = analyzer.llm.generate(prompt, max_tokens=650).text
    return {"question": question, "answer": answer}
