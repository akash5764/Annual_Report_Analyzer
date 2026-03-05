import os
import sys
from typing import List, Dict, Any, Optional

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool

# --------------------------------------------------------------------
# Ensure project root is on sys.path so imports work
# --------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# These are your existing high-level tools
from tools_layer.report_tools import tool_process_pdf, tool_answer_question


# --------------------------------------------------------------------
# Wrap existing functions as CrewAI tools
# --------------------------------------------------------------------
@tool
def process_pdf_tool(pdf_path: str, llm_provider: str = "groq") -> Dict[str, Any]:
    """
    Process an annual report PDF and return structured analysis.

    Returns a dict with:
    - summary
    - performance_commentary
    - kpis
    - fin_tables
    - chunks
    - text
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at path: {pdf_path}")
    return tool_process_pdf(pdf_path, llm_provider=llm_provider)


@tool
def answer_question_tool(
    question: str,
    chunks: List[str],
    llm_provider: str = "groq",
) -> Dict[str, Any]:
    """
    RAG-based Q&A over an already processed annual report.

    Uses the chunks returned from process_pdf_tool.
    """
    if not chunks:
        raise ValueError("No chunks provided for Q&A.")
    return tool_answer_question(
        question=question,
        chunks=chunks,
        llm_provider=llm_provider,
    )


# --------------------------------------------------------------------
# Define real agents
# --------------------------------------------------------------------
pdf_analyst_agent = Agent(
    name="PDF Financial Analyst",
    role="Senior financial analyst specialised in reading annual report PDFs.",
    goal=(
        "Ingest the annual report PDF, extract KPIs, tables and a clear summary, "
        "and produce a clean JSON-like analysis object."
    ),
    backstory=(
        "You work in equity research and regularly read long annual reports, "
        "summarise them, and surface key numbers for portfolio managers."
    ),
    tools=[process_pdf_tool],
    allow_delegation=False,
    verbose=True,
)

qa_agent = Agent(
    name="Annual Report Q&A Specialist",
    role="Expert financial Q&A assistant for a specific annual report.",
    goal=(
        "Answer questions about the processed annual report using only the provided "
        "chunks and tools, with numeric detail and brief explanation."
    ),
    backstory=(
        "You help investors and students understand an annual report by answering "
        "their questions using numbers and short interpretations."
    ),
    tools=[answer_question_tool],
    allow_delegation=False,
    verbose=True,
)


# --------------------------------------------------------------------
# Tasks builders
# --------------------------------------------------------------------
def build_process_pdf_task(pdf_path: str, llm_provider: str = "groq") -> Task:
    """
    Build a CrewAI Task that processes a PDF via pdf_analyst_agent.
    """
    description = (
        "Process the given annual report PDF and return structured analysis.\n\n"
        f"PDF PATH: {pdf_path}\n\n"
        "Use the tool to extract:\n"
        "- Executive summary\n"
        "- Performance commentary\n"
        "- Key financial KPIs (Revenue, Profit, Assets, ROE, ROA, margins, etc.)\n"
        "- Financial tables (income statement, balance sheet, segment, geography)\n"
        "- Clean text chunks for later Q&A.\n"
    )

    expected_output = (
        "A short explanation (4–6 bullet points) describing the company performance "
        "and a JSON-like object with keys: "
        "summary, performance_commentary, kpis, fin_tables, chunks, text."
    )

    return Task(
        description=description,
        expected_output=expected_output,
        agent=pdf_analyst_agent,
        tools=[process_pdf_tool],
        # Pass config via arguments – crewai will forward kwargs to the tool
        params={"pdf_path": pdf_path, "llm_provider": llm_provider},
        verbose=True,
    )


def build_qa_task(
    question: str,
    llm_provider: str = "groq",
    context_task: Optional[Task] = None,
) -> Task:
    """
    Build a CrewAI Task that answers a question using chunks from a previous task.
    context_task should be the Task returned by build_process_pdf_task.
    """
    description = (
        "Answer a question about the processed annual report.\n\n"
        f"QUESTION: {question}\n\n"
        "Use the chunks produced by the PDF processing task as context. "
        "Call the Q&A tool (RAG + LLM) to generate an answer.\n"
        "Respond in 6–10 bullet points with key numbers and a brief interpretation."
    )

    expected_output = (
        "6–10 bullet points directly answering the question with numbers, "
        "followed by 1–2 sentences of interpretation."
    )

    # The chunks will be provided via context (from the first task's result)
    return Task(
        description=description,
        expected_output=expected_output,
        agent=qa_agent,
        tools=[answer_question_tool],
        context=[context_task] if context_task is not None else [],
        params={
            "question": question,
            # chunks will actually be taken from context, but this keeps the signature clear
            "llm_provider": llm_provider,
        },
        verbose=True,
    )


# --------------------------------------------------------------------
# Crew builder
# --------------------------------------------------------------------
def build_annual_report_crew(
    pdf_path: str,
    question: Optional[str] = None,
    llm_provider: str = "groq",
) -> Crew:
    """
    Build a real multi-agent crew:

    - Agent 1 (pdf_analyst_agent): processes the PDF
    - Agent 2 (qa_agent): optionally answers a question using the chunks
      produced by Agent 1

    process='sequential' ensures Agent 1 runs before Agent 2.
    """
    process_task = build_process_pdf_task(pdf_path=pdf_path, llm_provider=llm_provider)
    tasks = [process_task]

    if question:
        qa_task = build_qa_task(
            question=question,
            llm_provider=llm_provider,
            context_task=process_task,
        )
        tasks.append(qa_task)

    crew = Crew(
        agents=[pdf_analyst_agent, qa_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )
    return crew


# --------------------------------------------------------------------
# Simple CLI entrypoint for testing
# --------------------------------------------------------------------
if __name__ == "__main__":
    # Adjust path + question as needed
    pdf_path = os.path.join(PROJECT_ROOT, "tmp", "TataIndustriesAnnualReportFY2024-25.pdf")
    question = "What was the impact of inflation on margins in FY2024-25?"

    crew = build_annual_report_crew(pdf_path=pdf_path, question=question, llm_provider="groq")
    result = crew.kickoff()

    print("\n=== CREW RESULT ===")
    print(result)
