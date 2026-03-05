from agents.crew_agents import build_annual_report_crew

crew = build_annual_report_crew(
    pdf_path="tmp/TataIndustriesAnnualReportFY2024-25.pdf",
    question="How did profit change vs last year?",
    llm_provider="groq",
)
result = crew.kickoff()
print(result)
