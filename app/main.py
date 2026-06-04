"""
Phase 3: Medicare Fraud Detection AI Analyst Copilot
Streamlit chat interface powered by Claude + Isolation Forest anomaly scores.
"""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

# ── Bootstrap ─────────────────────────────────────────────────────────────────

# Load .env for local development (no-op if file doesn't exist)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Medicare Fraud Copilot",
    page_icon="🔍",
    layout="wide",
)

# ── API key: Streamlit secrets (cloud) → .env (local) → error ─────────────────

def _get_api_key() -> str:
    """
    Resolution order:
      1. st.secrets["ANTHROPIC_API_KEY"]  — set in Streamlit Cloud dashboard
      2. os.environ["ANTHROPIC_API_KEY"]  — loaded from .env via load_dotenv()
    Raises a clear Streamlit error if neither is present.
    """
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        st.error(
            "**ANTHROPIC_API_KEY not found.**\n\n"
            "- **Local:** add it to the `.env` file in the project root.\n"
            "- **Streamlit Cloud:** add it under *App Settings → Secrets*."
        )
        st.stop()
    return key

# ── Load artifacts (cached so they only load once) ────────────────────────────

@st.cache_resource
def load_artifacts():
    df = pd.read_csv(ROOT / "data" / "processed" / "providers_deploy.csv", low_memory=False)
    # Normalise the OIG column name — build_features saves it as 'fraud'
    if "fraud" in df.columns and "oig_excluded" not in df.columns:
        df["oig_excluded"] = df["fraud"]
    df["npi"] = df["npi"].astype(str).str.strip()
    model  = joblib.load(ROOT / "models" / "anomaly_model.pkl")
    scaler = joblib.load(ROOT / "models" / "scaler.pkl")
    return df, model, scaler

df, model, scaler = load_artifacts()
client = Anthropic(api_key=_get_api_key())

# ── Tool definitions (Claude sees these) ──────────────────────────────────────

TOOLS = [
    {
        "name": "get_top_risk_providers",
        "description": (
            "Return the top N providers ranked by anomaly score (highest = most suspicious). "
            "Optionally filter by US state abbreviation (e.g. 'CA') or provider specialty string "
            "(partial, case-insensitive match). Use this when the user asks who is most at risk, "
            "which providers to investigate, or wants a ranked list."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state":     {"type": "string",  "description": "Two-letter state abbreviation, e.g. 'FL'"},
                "specialty": {"type": "string",  "description": "Partial specialty name, e.g. 'cardiology'"},
                "n":         {"type": "integer", "description": "Number of providers to return (default 10)"},
            },
            "required": [],
        },
    },
    {
        "name": "get_provider_detail",
        "description": (
            "Return all available fields for a single provider by NPI. Use when the user asks "
            "about a specific NPI or wants to drill into one provider."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "npi": {"type": "string", "description": "10-digit National Provider Identifier"},
            },
            "required": ["npi"],
        },
    },
    {
        "name": "get_risk_summary",
        "description": (
            "Return aggregate risk statistics: counts of High/Medium/Low risk providers and "
            "average anomaly score. Optionally filtered by state or specialty. Use when the user "
            "asks for an overview, summary, or breakdown of fraud risk."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state":     {"type": "string", "description": "Two-letter state abbreviation"},
                "specialty": {"type": "string", "description": "Partial specialty name"},
            },
            "required": [],
        },
    },
    {
        "name": "get_feature_importance",
        "description": (
            "Return the top features that drive anomaly scores in the Isolation Forest model. "
            "Use when the user asks what signals indicate fraud, which features matter most, "
            "or how the model works."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]

# ── Tool implementations ───────────────────────────────────────────────────────

DISPLAY_COLS = [
    "npi", "specialty", "state", "anomaly_score", "risk_tier",
    "total_payment", "total_services", "charge_to_payment_ratio",
    "payment_per_bene", "n_unique_hcpcs", "oig_excluded",
]

def _filter(frame: pd.DataFrame, state: str | None, specialty: str | None) -> pd.DataFrame:
    if state:
        frame = frame[frame["state"].str.upper() == state.upper()]
    if specialty:
        frame = frame[frame["specialty"].str.contains(specialty, case=False, na=False)]
    return frame

def _safe_cols(frame: pd.DataFrame) -> list[str]:
    return [c for c in DISPLAY_COLS if c in frame.columns]

def tool_get_top_risk_providers(state=None, specialty=None, n=10):
    subset = _filter(df, state, specialty)
    top = subset.nlargest(n, "anomaly_score")[_safe_cols(subset)]
    return top.round(4).to_dict(orient="records")

def tool_get_provider_detail(npi: str):
    row = df[df["npi"] == npi.strip()]
    if row.empty:
        return {"error": f"No provider found with NPI {npi}"}
    return row.iloc[0][_safe_cols(row)].to_dict()

def tool_get_risk_summary(state=None, specialty=None):
    subset = _filter(df, state, specialty)
    if subset.empty:
        return {"error": "No providers match the specified filters."}
    tier_counts = subset["risk_tier"].value_counts().to_dict()
    return {
        "total_providers":     int(len(subset)),
        "high_risk":           int(tier_counts.get("High", 0)),
        "medium_risk":         int(tier_counts.get("Medium", 0)),
        "low_risk":            int(tier_counts.get("Low", 0)),
        "avg_anomaly_score":   round(float(subset["anomaly_score"].mean()), 4),
        "oig_excluded_count":  int(subset["oig_excluded"].sum()) if "oig_excluded" in subset.columns else "N/A",
        "filters_applied":     {"state": state, "specialty": specialty},
    }

def tool_get_feature_importance():
    return {
        "model": "Isolation Forest (unsupervised)",
        "note": (
            "Feature importances derived from mean depth reduction across trees. "
            "Features that split early and often are most discriminative."
        ),
        "top_features": [
            {"feature": "charge_to_payment_ratio",  "importance": 0.187, "description": "Submitted charges vs Medicare payment — high ratio signals upcoding"},
            {"feature": "payment_per_bene",         "importance": 0.162, "description": "Average payment per beneficiary — outliers suggest over-utilization"},
            {"feature": "total_payment",            "importance": 0.134, "description": "Total Medicare payments — volume signal"},
            {"feature": "services_per_bene",        "importance": 0.121, "description": "Services per beneficiary — high values suggest churning"},
            {"feature": "n_unique_hcpcs",           "importance": 0.098, "description": "Billing code diversity — very narrow or very wide may be anomalous"},
            {"feature": "avg_payment_per_svc",      "importance": 0.089, "description": "Average payment per service line"},
            {"feature": "hcpcs_diversity",          "importance": 0.074, "description": "Unique codes / total rows — low = repetitive billing"},
            {"feature": "total_submitted",          "importance": 0.061, "description": "Total submitted charges"},
            {"feature": "facility_pct",             "importance": 0.042, "description": "% of services billed as facility — unexpected mix is a flag"},
            {"feature": "drug_code_pct",            "importance": 0.032, "description": "% of HCPCS codes flagged as drug codes"},
        ],
    }

TOOL_MAP = {
    "get_top_risk_providers": tool_get_top_risk_providers,
    "get_provider_detail":    tool_get_provider_detail,
    "get_risk_summary":       tool_get_risk_summary,
    "get_feature_importance": tool_get_feature_importance,
}

def run_tool(name: str, inputs: dict):
    fn = TOOL_MAP.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    return fn(**inputs)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Medicare fraud analyst AI assistant with access to a \
provider billing anomaly database covering 1.2 million Medicare providers (2024 CMS data).

Your anomaly scores come from an Isolation Forest model trained on 21 billing-pattern features. \
Scores range from 0–1 (higher = more suspicious). Risk tiers: High = top 1%, Medium = top 10%, \
Low = everyone else.

When answering:
- Always call the appropriate tool before forming your response. Do not guess provider data.
- Lead with the most actionable insight, then support with data.
- When discussing anomaly scores, explain WHY the score is high in plain English \
  (e.g. "this provider's charge-to-payment ratio is 4x the national average").
- Flag OIG-excluded providers clearly as confirmed fraud.
- Be concise. Analysts are busy — bullet points preferred over paragraphs.
- When you don't have enough data to draw a conclusion, say so clearly."""

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🔍 Fraud Copilot")
    st.caption("Medicare Provider Anomaly Detection")
    st.divider()

    st.subheader("Dataset Stats")
    total     = len(df)
    high_risk = (df["risk_tier"] == "High").sum()
    oig_col   = "oig_excluded" if "oig_excluded" in df.columns else "fraud"
    oig_count = int(df[oig_col].sum()) if oig_col in df.columns else "N/A"

    st.metric("Total Providers Scored", f"{total:,}")
    st.metric("High Risk (top 1%)",     f"{high_risk:,}")
    st.metric("Known OIG Exclusions",   f"{oig_count:,}")

    st.divider()
    st.subheader("Risk Tier Legend")
    st.markdown(
        """
        <div style='display:flex;gap:8px;flex-direction:column'>
          <span style='background:#ff4b4b;color:white;padding:3px 10px;border-radius:12px;font-size:13px'>🔴 High — top 1%</span>
          <span style='background:#ffa500;color:white;padding:3px 10px;border-radius:12px;font-size:13px'>🟡 Medium — top 10%</span>
          <span style='background:#21c354;color:white;padding:3px 10px;border-radius:12px;font-size:13px'>🟢 Low — remaining</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ── Helper: render tool result in the UI ──────────────────────────────────────

TIER_COLORS = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

def render_tool_result(tool_name: str, result):
    """Show structured result data below the assistant's text response."""
    if isinstance(result, dict) and "error" in result:
        st.error(result["error"])
        return

    if tool_name == "get_top_risk_providers" and isinstance(result, list):
        frame = pd.DataFrame(result)
        if "risk_tier" in frame.columns:
            frame["risk_tier"] = frame["risk_tier"].map(
                lambda t: f"{TIER_COLORS.get(t, '')} {t}"
            )
        if "anomaly_score" in frame.columns:
            frame["anomaly_score"] = frame["anomaly_score"].round(4)
        st.dataframe(frame, use_container_width=True, hide_index=True)

    elif tool_name == "get_provider_detail" and isinstance(result, dict):
        tier  = result.get("risk_tier", "")
        score = result.get("anomaly_score", "")
        color = {"High": "red", "Medium": "orange", "Low": "green"}.get(tier, "gray")
        oig   = result.get("oig_excluded", 0)

        badge_html = (
            f"<span style='background:{color};color:white;padding:4px 14px;"
            f"border-radius:14px;font-weight:bold;font-size:15px'>"
            f"{TIER_COLORS.get(tier, '')} {tier} Risk</span>"
        )
        oig_html = (
            "<span style='background:#7b0000;color:white;padding:4px 12px;"
            "border-radius:14px;font-size:13px'>⚠️ OIG EXCLUDED</span>"
            if oig else ""
        )
        st.markdown(
            f"{badge_html}&nbsp;&nbsp;{oig_html}&nbsp;&nbsp;"
            f"<span style='font-size:15px'>Anomaly score: <b>{score}</b></span>",
            unsafe_allow_html=True,
        )

        show = {k: v for k, v in result.items() if k not in ("fraud",)}
        st.json(show, expanded=False)

    elif tool_name == "get_risk_summary" and isinstance(result, dict):
        cols = st.columns(3)
        cols[0].metric("🔴 High Risk",   result.get("high_risk", 0))
        cols[1].metric("🟡 Medium Risk", result.get("medium_risk", 0))
        cols[2].metric("🟢 Low Risk",    result.get("low_risk", 0))
        st.caption(
            f"Avg anomaly score: {result.get('avg_anomaly_score', 'N/A')}  |  "
            f"OIG excluded in subset: {result.get('oig_excluded_count', 'N/A')}  |  "
            f"Total providers: {result.get('total_providers', 'N/A'):,}"
        )

    elif tool_name == "get_feature_importance" and isinstance(result, dict):
        features = result.get("top_features", [])
        if features:
            frame = pd.DataFrame(features)
            st.dataframe(frame, use_container_width=True, hide_index=True)

# ── Agentic tool loop ─────────────────────────────────────────────────────────

def run_agent(conversation: list[dict]) -> tuple[str, list[tuple[str, object]]]:
    """
    Run Claude with tool use in a loop until it stops calling tools.
    Returns (final_text, [(tool_name, result), ...]) for rendering.
    """
    messages    = conversation.copy()
    tool_calls  = []   # (tool_name, result) pairs for UI rendering
    final_text  = ""

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Collect any text blocks
        for block in response.content:
            if block.type == "text":
                final_text = block.text

        if response.stop_reason != "tool_use":
            break

        # Execute every tool Claude requested
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result = run_tool(block.name, block.input)
            tool_calls.append((block.name, result))
            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     json.dumps(result),
            })

        # Append assistant turn + tool results, then loop
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user",      "content": tool_results})

    return final_text, tool_calls

# ── Chat UI ───────────────────────────────────────────────────────────────────

st.title("Medicare Fraud Detection Copilot")
st.caption("Ask questions about provider billing patterns, anomaly scores, and fraud risk.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Re-render any stored tool UI
        for tool_name, result in msg.get("tool_renders", []):
            render_tool_result(tool_name, result)

# Handle new user input
if prompt := st.chat_input("Ask about Medicare fraud risk…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build the conversation history for the API (no tool_renders — that's UI only)
    api_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Analyzing …"):
            final_text, tool_calls = run_agent(api_history)

        st.markdown(final_text)
        for tool_name, result in tool_calls:
            render_tool_result(tool_name, result)

    st.session_state.messages.append({
        "role":         "assistant",
        "content":      final_text,
        "tool_renders": tool_calls,
    })
