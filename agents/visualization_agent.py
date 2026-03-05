import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re

class VisualizationAgent:
    """
    Visualization helper for KPIs and fin_tables (income, segment, geography).
    Existing charts are preserved; a few additional views are added.
    """

    # ------------- existing charts (unchanged) -------------

    def kpi_bar_chart(self, kpis: dict, selected: list = None):
        data = {k: v for k, v in kpis.items() if isinstance(v, (int, float))}
        if not data:
            return None
        df = pd.DataFrame(list(data.items()), columns=["Metric", "Value"])
        if selected:
            df = df[df["Metric"].isin(selected)]
        if df.empty:
            return None
        fig = px.bar(
            df,
            x="Metric",
            y="Value",
            text="Value",
            title="Key Financial Metrics",
            color="Value",
            color_continuous_scale=px.colors.sequential.Viridis,
        )
        fig.update_traces(textposition="outside")
        return fig

    def profit_pie_chart(self, kpis: dict):
        margin_data = {
            k: v
            for k, v in kpis.items()
            if ("margin" in k.lower() or "profit" in k.lower())
            and isinstance(v, (int, float))
        }
        if not margin_data:
            return None
        df = pd.DataFrame(list(margin_data.items()), columns=["Metric", "Value"])
        fig = px.pie(
            df,
            names="Metric",
            values="Value",
            title="Profitability Distribution",
        )
        return fig

    def income_statement_chart(self, fin_tables: dict):
        inc = fin_tables.get("income_statement") or []
        if not inc:
            return None
        df = pd.DataFrame(inc)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None
        keep = [
            "Total Income",
            "Total Expenditure",
            "Profit before tax",
            "Profit after tax",
            "EPS",
        ]
        df_key = df[df["metric"].isin(keep)]
        if df_key.empty:
            df_key = df
        fig = px.bar(
            df_key,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Income Statement (YoY)",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Item", yaxis_title="Value")
        return fig

    def segment_revenue_chart(self, fin_tables: dict):
        seg = fin_tables.get("segment_breakdown") or []
        if not seg:
            return None
        df = pd.DataFrame(seg)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None
        if "type" in df.columns:
            df_rev = df[df["type"].str.lower() == "revenue"]
        else:
            df_rev = df
        if df_rev.empty:
            df_rev = df
        fig = px.bar(
            df_rev,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Segment Revenue by Year",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Segment", yaxis_title="Revenue")
        return fig

    def segment_margin_chart(self, fin_tables: dict):
        seg = fin_tables.get("segment_breakdown") or []
        if not seg:
            return None
        df = pd.DataFrame(seg)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None
        if "type" in df.columns:
            df_m = df[df["type"].str.lower().str.contains("margin")]
        else:
            df_m = df[(df["value"] >= 0) & (df["value"] <= 100)]
        if df_m.empty:
            return None
        fig = px.bar(
            df_m,
            x="metric",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Segment Margin (%)",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Segment", yaxis_title="Margin (%)")
        return fig

    def geography_revenue_chart(self, fin_tables: dict):
        geo = fin_tables.get("geography_breakdown") or []
        if not geo:
            return None
        df = pd.DataFrame(geo)
        if not {"category", "value", "period"}.issubset(df.columns):
            return None
        fig = px.bar(
            df,
            x="category",
            y="value",
            color="period",
            barmode="group",
            text="value",
            title="Revenue by Geography",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Region", yaxis_title="Revenue")
        return fig

    def fallback_numbers_chart(self, text: str):
        numbers = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\b", text)]
        if not numbers:
            return None
        df = pd.DataFrame({"Index": range(1, len(numbers) + 1), "Value": numbers})
        fig = px.bar(
            df,
            x="Index",
            y="Value",
            text="Value",
            title="Numeric Values (Fallback)",
        )
        fig.update_traces(textposition="outside")
        return fig

    # ------------- new extra visualizations -------------

    def kpi_timeseries_chart(self, fin_tables: dict):
        """
        Line chart of key metrics over periods, if income_statement is multi-period.
        """
        inc = fin_tables.get("income_statement") or []
        if not inc:
            return None
        df = pd.DataFrame(inc)
        if not {"metric", "value", "period"}.issubset(df.columns):
            return None
        keep = ["Total Income", "Profit after tax", "Profit before tax"]
        df_ts = df[df["metric"].isin(keep)]
        if df_ts.empty or df_ts["period"].nunique() <= 1:
            return None
        fig = px.line(
            df_ts,
            x="period",
            y="value",
            color="metric",
            markers=True,
            title="Key Income Metrics Over Time",
        )
        fig.update_layout(xaxis_title="Period", yaxis_title="Value")
        return fig

    def capital_structure_chart(self, kpis: dict):
        """
        Stacked bar of Assets, Liabilities, Equity (single-period view).
        """
        assets = kpis.get("TotalAssets") or kpis.get("Assets")
        liab = kpis.get("TotalLiabilities") or kpis.get("Liabilities")
        equity = kpis.get("Equity")
        data = {
            "Total Assets": assets if isinstance(assets, (int, float)) else None,
            "Total Liabilities": liab if isinstance(liab, (int, float)) else None,
            "Equity": equity if isinstance(equity, (int, float)) else None,
        }
        data = {k: v for k, v in data.items() if v is not None}
        if not data:
            return None
        df = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in data.items()]
        )
        fig = px.bar(
            df,
            x="Metric",
            y="Value",
            text="Value",
            title="Capital Structure (Assets vs Liabilities vs Equity)",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="Item", yaxis_title="Value")
        return fig
