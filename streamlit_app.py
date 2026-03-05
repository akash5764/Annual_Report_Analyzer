import os
import sys

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from tools_layer.report_tools import tool_process_pdf, tool_answer_question
from agents.visualization_agent import VisualizationAgent

ENV_PATH = os.path.join(PROJECT_ROOT, "api_key.env")
if os.path.exists(ENV_PATH):
    load_dotenv(ENV_PATH)

st.set_page_config(
    page_title="Agentic Annual Report Analyzer",
    layout="wide",
)

st.title("📊 Agentic Annual Report Analyzer")
st.markdown(
    """
This app uses **CrewAI-style tools and FinGPT-style analysis** to:
- 📥 Ingest annual report PDFs.
- 📈 Extract KPIs and financial tables.
- 🧾 Summarize performance.
- ❓ Answer questions with numeric interpretation.
- 📊 Provide static and dynamic dashboards.
"""
)

with st.sidebar:
    st.header("⚙️ Configuration")

    llm_provider_ui = st.radio(
        "Select LLM Provider:",
        ["⚡ Groq (Cloud, Fast)", "💻 FinGPT (HF Local)"],
        index=0,
    )

    if "Groq" in llm_provider_ui:
        selected_provider = "groq"
    else:
        selected_provider = "fingpt"

    debug_mode = st.checkbox("🐞 Debug Mode", value=False)

    st.markdown("---")
    st.markdown(
        "1. 📄 Upload an annual report PDF.\n"
        "2. ▶️ Click **Process Document**.\n"
        "3. 📊 Explore summary, KPIs, dashboards, and ❓ ask questions."
    )

if "report_state" not in st.session_state:
    st.session_state.report_state = None

tab1, tab2, tab3 = st.tabs(
    [
        "📥 Upload & Process",
        "📊 Summary, KPIs & Dashboards",
        "❓ Ask Question",
    ]
)

# ---------------- Tab 1: Upload & Process ----------------

with tab1:
    st.header("📥 Upload & Process Document")

    uploaded_file = st.file_uploader("Upload PDF file", type="pdf")
    process_btn = st.button("🚀 Process Document", type="primary")

    if uploaded_file and process_btn:
        with st.spinner("⏳ Processing PDF with tools..."):
            try:
                tmp_dir = os.path.join(PROJECT_ROOT, "tmp")
                os.makedirs(tmp_dir, exist_ok=True)
                pdf_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                result = tool_process_pdf(pdf_path, llm_provider=selected_provider)
                st.session_state.report_state = {
                    "pdf_path": pdf_path,
                    "result": result,
                }
                st.success("✅ Processing complete.")
            except Exception as e:
                st.error(f"❌ Processing failed: {e}")
                if debug_mode:
                    st.exception(e)

    if st.session_state.report_state:
        st.info(
            f"📂 Current document: **{os.path.basename(st.session_state.report_state['pdf_path'])}**. "
            "Use other tabs to explore analysis."
        )
    else:
        st.warning("📄 Upload a PDF and click **Process Document** to start.")

# ---------------- Tab 2: Summary, KPIs & Dashboards ----------------

with tab2:
    st.header("📊 Summary, KPIs & Dashboards")

    state = st.session_state.report_state
    if not state:
        st.warning("⚠️ No processed report. Please process a PDF first.")
    else:
        result = state["result"]
        summary = result.get("summary")
        commentary = result.get("performance_commentary")
        kpis = result.get("kpis") or {}
        fin_tables = result.get("fin_tables") or {}
        text = result.get("text") or ""

        # Backup calculation for ROE and ROA if missing
        if (
            ("ROE" not in kpis or kpis.get("ROE") is None)
            and kpis.get("Equity") is not None
            and kpis.get("ProfitAfterTax") is not None
        ):
            try:
                kpis["ROE"] = float(kpis["ProfitAfterTax"]) / float(kpis["Equity"])
            except Exception:
                pass

        if (
            ("ROA" not in kpis or kpis.get("ROA") is None)
            and kpis.get("TotalAssets") is not None
            and kpis.get("ProfitAfterTax") is not None
        ):
            try:
                kpis["ROA"] = float(kpis["ProfitAfterTax"]) / float(kpis["TotalAssets"])
            except Exception:
                pass

        st.subheader("📌 Static Dashboard")

        # Revenue: try multiple common KPI names, then any 'revenue' key
        rev = (
            kpis.get("Revenue")
            or kpis.get("RevenueFromOperations")
            or kpis.get("TotalIncome")
        )
        if rev is None:
            for k, v in kpis.items():
                if "revenue" in k.lower() and isinstance(v, (int, float)):
                    rev = v
                    break

        # Net income / profit: try several common keys, then any 'profit'
        net = (
            kpis.get("NetIncome")
            or kpis.get("ProfitAfterTax")
            or kpis.get("Profit for the year")
            or kpis.get("ProfitAfterTax")
            or kpis.get("Profit")
        )
        if net is None:
            for k, v in kpis.items():
                if "profit" in k.lower() and isinstance(v, (int, float)):
                    net = v
                    break

        assets = kpis.get("TotalAssets") or kpis.get("Assets")
        liab = kpis.get("TotalLiabilities") or kpis.get("Liabilities")
        equity = kpis.get("Equity")
        roe = kpis.get("ROE")
        roa = kpis.get("ROA")
        pm = kpis.get("ProfitMargin")

        c1, c2, c3 = st.columns(3)
        c1.metric("💰 Revenue", f"{rev:,.0f}" if isinstance(rev, (int, float)) else "N/A")
        c2.metric("🏦 Net Income", f"{net:,.0f}" if isinstance(net, (int, float)) else "N/A")
        c3.metric(
            "📈 Profit Margin",
            f"{pm*100:.2f} %" if isinstance(pm, (int, float)) else "N/A",
        )

        c4, c5, c6 = st.columns(3)
        c4.metric("🏛️ Total Assets", f"{assets:,.0f}" if isinstance(assets, (int, float)) else "N/A")
        c5.metric("📉 Total Liabilities", f"{liab:,.0f}" if isinstance(liab, (int, float)) else "N/A")
        c6.metric("⚖️ Equity", f"{equity:,.0f}" if isinstance(equity, (int, float)) else "N/A")

        c7, c8 = st.columns(2)
        c7.metric("🎯 ROE", f"{roe*100:.2f} %" if isinstance(roe, (int, float)) else "N/A")
        c8.metric("📊 ROA", f"{roa*100:.2f} %" if isinstance(roa, (int, float)) else "N/A")

        if summary:
            st.subheader("🧾 Executive Summary")
            st.markdown(summary)

        if commentary:
            st.subheader("📌 Performance Interpretation")
            st.markdown(commentary)

        st.markdown("---")
        st.subheader("📊 Dynamic KPI Explorer & Visualizations")

        vis = VisualizationAgent()

        # KPI table + main bar chart
        numeric_kpis = {k: v for k, v in kpis.items() if isinstance(v, (int, float))}
        if numeric_kpis:
            df_kpi = pd.DataFrame(
                [{"Metric": k, "Value": v} for k, v in numeric_kpis.items()]
            )
            metrics = df_kpi["Metric"].tolist()
            selected = st.multiselect(
                "📌 Select KPIs to visualize",
                metrics,
                default=metrics[: min(5, len(metrics))],
            )
            fig_kpi = vis.kpi_bar_chart(kpis, selected)
            if fig_kpi:
                st.plotly_chart(fig_kpi, use_container_width=True)
            st.dataframe(df_kpi, use_container_width=True)

        # Existing charts
        col1, col2 = st.columns(2)
        with col1:
            fig_profit = vis.profit_pie_chart(kpis)
            if fig_profit:
                st.plotly_chart(fig_profit, use_container_width=True)
        with col2:
            fig_income = vis.income_statement_chart(fin_tables)
            if fig_income:
                st.plotly_chart(fig_income, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig_seg_rev = vis.segment_revenue_chart(fin_tables)
            if fig_seg_rev:
                st.plotly_chart(fig_seg_rev, use_container_width=True)
        with col4:
            fig_seg_margin = vis.segment_margin_chart(fin_tables)
            if fig_seg_margin:
                st.plotly_chart(fig_seg_margin, use_container_width=True)

        fig_geo = vis.geography_revenue_chart(fin_tables)
        if fig_geo:
            st.plotly_chart(fig_geo, use_container_width=True)

        fig_fallback = vis.fallback_numbers_chart(text)
        if fig_fallback:
            st.plotly_chart(fig_fallback, use_container_width=True)

        # Extra visualizations (non-breaking)
        col_ts, col_cap = st.columns(2)
        with col_ts:
            fig_ts = vis.kpi_timeseries_chart(fin_tables)
            if fig_ts:
                st.plotly_chart(fig_ts, use_container_width=True)

        with col_cap:
            fig_cap = vis.capital_structure_chart(kpis)
            if fig_cap:
                st.plotly_chart(fig_cap, use_container_width=True)

# ---------------- Tab 3: Q&A ----------------

with tab3:
    st.header("❓ Ask Questions About the Report")

    state = st.session_state.report_state
    if not state:
        st.warning("⚠️ No processed report. Please process a PDF first.")
    else:
        result = state["result"]
        chunks = result.get("chunks") or []
        if not chunks:
            st.warning("⚠️ No text chunks found for Q&A.")
        else:
            with st.form("qa_form"):
                question = st.text_input("💬 Enter your question")
                submitted = st.form_submit_button("🧠 Get Answer")

            if submitted and question:
                with st.spinner("🤖 Answering with tools + LLM..."):
                    try:
                        qa_res = tool_answer_question(
                            question=question,
                            chunks=chunks,
                            llm_provider=selected_provider,
                        )
                        st.success(qa_res["answer"])
                    except Exception as e:
                        st.error(f"❌ Failed to answer question: {e}")
                        if debug_mode:
                            st.exception(e)
