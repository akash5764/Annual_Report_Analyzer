import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from groq import Groq
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, "api_key.env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)


@dataclass
class LLMResponse:
    text: str


class GroqLLM:
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set in api_key.env")
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 512) -> LLMResponse:
        chat = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial analysis assistant. "
                        "Be concise, numeric where possible, and avoid speculation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.2,
        )
        text = chat.choices[0].message.content.strip()
        return LLMResponse(text=text)


class HFFinGPTLocal:
    def __init__(self, model_name: Optional[str] = None):
        # Make sure model_name is never None / empty for transformers
        env_name = os.getenv("FINGPT_MODEL_NAME", "").strip()

        if model_name is not None and str(model_name).strip():
            final_name = str(model_name).strip()
        elif env_name:
            final_name = env_name
        else:
            final_name = "FinGPT/fingpt-mt_chatglm2-6b_lora"

        self.model_name = final_name

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def generate(self, prompt: str, max_tokens: int = 512) -> LLMResponse:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.2,
            do_sample=False,
        )
        text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        if text.startswith(prompt):
            text = text[len(prompt):].strip()
        return LLMResponse(text=text)


class FinGPTAnalyzer:
    def __init__(self, llm):
        self.llm = llm

    def generate_summary(self, text: str) -> str:
        prompt = (
            "You are a FinGPT-style financial language model. "
            "Provide an executive summary of the following annual report. "
            "Highlight business overview, key segments, major events, risk factors, "
            "and overall financial performance. Use 8–12 bullet points.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        return self.llm.generate(prompt, max_tokens=900).text

    def extract_financial_metrics(self, text: str) -> dict:
        prompt = (
            "From the annual report text below, extract key financial KPIs as a JSON object.\n"
            "Include at least the following fields (use null if not available):\n"
            "- Revenue\n"
            "- RevenueFromOperations\n"
            "- ProfitBeforeExceptionalItemsAndTax\n"
            "- ProfitAfterTax\n"
            "- OperatingIncome\n"
            "- EPS\n"
            "- TotalAssets\n"
            "- TotalLiabilities\n"
            "- TotalEquity\n"
            "- TotalLiabilitiesAndEquity\n"
            "- ROE\n"
            "- ROA\n"
            "- ProfitMargin\n"
            "Use numeric values only (lakhs or crores as in the report).\n"
            "Return ONLY valid JSON.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        raw = self.llm.generate(prompt, max_tokens=900).text
        import json

        default = {
            "Revenue": None,
            "RevenueFromOperations": None,
            "ProfitBeforeExceptionalItemsAndTax": None,
            "ProfitAfterTax": None,
            "OperatingIncome": None,
            "EPS": None,
            "TotalAssets": None,
            "TotalLiabilities": None,
            "TotalEquity": None,
            "TotalLiabilitiesAndEquity": None,
            "ROE": None,
            "ROA": None,
            "ProfitMargin": None,
        }

        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
        except Exception:
            data = {}

        for k in default:
            data.setdefault(k, default[k])
        return data

    def extract_financial_tables(self, text: str) -> dict:
        prompt = (
            "From the annual report text below, identify key financial tables and "
            "convert them into structured JSON. Focus on:\n"
            "- Income statement (Total Income, Revenue from operations, Total Expenditure, "
            "Profit before tax, Profit after tax, EPS)\n"
            "- Balance sheet (Total Assets, Total Liabilities, Equity, Total liabilities and equity)\n"
            "- Segment revenue and operating margin by segment\n"
            "- Revenue by geography\n\n"
            "Return a JSON object with keys: 'income_statement', 'balance_sheet', "
            "'segment_breakdown', and 'geography_breakdown'. "
            "Each should be a list of dicts with at least: "
            "'metric', 'value', and 'period' or 'category'. "
            "Return ONLY valid JSON.\n\n"
            f"REPORT TEXT:\n{text[:15000]}"
        )
        raw = self.llm.generate(prompt, max_tokens=1200).text
        import json
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
        except Exception:
            data = {}
        return data

    def interpret_performance(self, metrics: dict) -> str:
        prompt = (
            "You are a financial analyst. Based on the structured KPI data below, "
            "write a concise narrative (6–10 bullet points) describing performance. "
            "Mention:\n"
            "- Whether revenue and profit improved or declined vs previous year (if both values exist).\n"
            "- Profitability (margins) and any weakness/strength.\n"
            "- Balance sheet strength: leverage (liabilities vs assets/equity).\n"
            "- Any key risks or concerns implied by the numbers.\n\n"
            f"KPI DATA (JSON):\n{metrics}\n\n"
            "Write the answer for a general investor audience."
        )
        return self.llm.generate(prompt, max_tokens=500).text


def get_fingpt_analyzer(provider: str = "groq") -> FinGPTAnalyzer:
    provider = provider.lower()
    if provider == "groq":
        llm = GroqLLM()
    else:
        llm = HFFinGPTLocal()
    return FinGPTAnalyzer(llm)
