# core/tools.py

import re
from typing import List, Dict, Any, Optional

import pdfplumber
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
    return text


def clean_text(raw_text: str) -> str:
    text = raw_text.replace("\xa0", " ").replace("\t", " ")
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ ]+", " ", text)
    return text.strip()


def smart_chunk_text(
    text: str,
    max_tokens: int = 512,
    min_chars: int = 500,
) -> List[str]:
    approx_char_limit = max_tokens * 4
    paragraphs = re.split(r"\n{2,}|(?<=\.)\s{2,}", text)
    chunks: List[str] = []
    current = ""

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue

        if re.search(r"\s{3,}", p) or "|" in p:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(p)
            continue

        if len(current) + len(p) <= approx_char_limit:
            current += (" " if current else "") + p
        else:
            if current:
                chunks.append(current)
            current = p

    if current:
        chunks.append(current)

    merged: List[str] = []
    buf = ""
    for c in chunks:
        if len(c) < min_chars:
            buf += (" " if buf else "") + c
        else:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(c)
    if buf:
        merged.append(buf)

    return merged


def extract_financial_kpis(text: str) -> Dict[str, Any]:
    def to_float(x: str) -> Optional[float]:
        x = x.replace(",", "").replace(" ", "")
        try:
            return float(x)
        except Exception:
            return None

    def find_number(patterns):
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return to_float(m.group(1))
        return None

    kpis: Dict[str, Any] = {}

    kpis["Revenue"] = find_number(
        [
            r"total income[^\d]*([\d,\.]+)",
            r"revenue from operations[^\d]*([\d,\.]+)",
            r"gross revenue[^\d]*([\d,\.]+)",
            r"income from operations[^\d]*([\d,\.]+)",
            r"total revenue[^\d]*([\d,\.]+)",
        ]
    )

    kpis["NetIncome"] = find_number(
        [
            r"net profit[^\d]*([\d,\.]+)",
            r"profit after tax[^\d]*([\d,\.]+)",
            r"profit for the year[^\d]*([\d,\.]+)",
        ]
    )

    kpis["Assets"] = find_number(
        [
            r"total assets[^\d]*([\d,\.]+)",
            r"sum total of assets[^\d]*([\d,\.]+)",
        ]
    )

    kpis["Liabilities"] = find_number(
        [
            r"total liabilities[^\d]*([\d,\.]+)",
        ]
    )

    kpis["Equity"] = find_number(
        [
            r"total equity[^\d]*([\d,\.]+)",
            r"shareholders['’] funds[^\d]*([\d,\.]+)",
            r"shareholders['’] equity[^\d]*([\d,\.]+)",
        ]
    )

    return kpis


class RAGIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatL2] = None
        self.documents: List[str] = []

    def _ensure_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build(self, sections: List[str]):
        if not sections:
            raise ValueError("No sections provided for FAISS index.")
        self._ensure_model()
        embeddings = self.model.encode(
            sections, convert_to_numpy=True, show_progress_bar=False
        )
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings.astype("float32"))
        self.index = index
        self.documents = sections

    def query(self, query: str, top_k: int = 3) -> List[str]:
        if self.index is None or not self.documents:
            return []
        self._ensure_model()
        q_emb = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(q_emb, top_k)
        return [self.documents[i] for i in I[0] if 0 <= i < len(self.documents)]
