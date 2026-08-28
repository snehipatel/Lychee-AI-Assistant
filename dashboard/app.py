"""Run via: streamlit run dashboard/app.py"""

import os
import sqlite3
import sys
from pathlib import Path

# Ensure project root is in sys.path when run via `streamlit run dashboard/app.py`
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pandas as pd
import streamlit as st

from lychee.logger.action_logger import ActionLogger
from lychee.mining.pattern_miner import PatternMiner

DB_PATH = os.path.join(str(project_root), "data", "lychee.db")
DB_PATH = os.path.normpath(DB_PATH)


def get_db_connection() -> sqlite3.Connection:
    """Get a read-only SQLite database connection."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="Lychee — Action Analytics",
    page_icon="🍒",
    layout="wide",
)

st.sidebar.title("🍒 Lychee Dashboard")
st.sidebar.caption("Solo AI Desktop Automation Analytics")

view = st.sidebar.radio(
    "Navigation",
    ["📋 Action Logs", "💡 Mined Macros", "⚠️ Failure Log"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Database Status**\n\n"
    f"📍 `{os.path.basename(DB_PATH)}`\n\n"
    f"{'🟢 Connected' if os.path.exists(DB_PATH) else '🔴 Not Found'}"
)


# ─── VIEW 1: Action Log Table ─────────────────────────────────────────────────

if view == "📋 Action Logs":
    st.title("📋 Action Execution Logs")
    st.caption("Historical record of all parsed and executed desktop actions.")

    if not os.path.exists(DB_PATH):
        st.warning(f"Database not found at `{DB_PATH}`. Run Lychee to generate logs.")
        st.stop()

    logger_inst = ActionLogger(db_path=DB_PATH)
    stats = logger_inst.get_stats()

    # Query full action logs
    conn = get_db_connection()
    df = pd.read_sql_query(
        """
        SELECT 
            id, session_id, timestamp, raw_text, action, target, 
            confidence, parser_type, execution_success, duration_ms, error_message
        FROM action_logs
        ORDER BY id DESC
        """,
        conn,
    )
    conn.close()

    # Most common action type
    most_common_action = "N/A"
    if not df.empty and "action" in df.columns:
        mode_series = df["action"].mode()
        if not mode_series.empty:
            most_common_action = str(mode_series.iloc[0])

    # Summary Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Actions", stats.get("total_actions", len(df)))
    with col2:
        st.metric("Success Rate", f"{stats.get('success_rate_pct', 0.0):.1f}%")
    with col3:
        st.metric("Successful Actions", stats.get("successful_actions", 0))
    with col4:
        st.metric("Most Common Action", most_common_action)

    st.markdown("---")

    if df.empty:
        st.info("No action logs recorded yet. Use Lychee to execute some commands!")
        st.stop()

    # Filters Row
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        sessions = ["All"] + list(df["session_id"].unique())
        selected_session = st.selectbox("Filter by Session ID", sessions)

    with f_col2:
        status_filter = st.selectbox("Filter by Execution Status", ["All", "Success Only", "Failure Only"])

    # Apply Filters
    filtered_df = df.copy()
    if selected_session != "All":
        filtered_df = filtered_df[filtered_df["session_id"] == selected_session]

    if status_filter == "Success Only":
        filtered_df = filtered_df[filtered_df["execution_success"] == 1]
    elif status_filter == "Failure Only":
        filtered_df = filtered_df[filtered_df["execution_success"] == 0]

    # Reorder columns for readability
    display_columns = [
        "timestamp", "raw_text", "action", "target",
        "execution_success", "duration_ms", "confidence", "parser_type", "error_message"
    ]
    display_df = filtered_df[display_columns].copy()
    display_df["execution_success"] = display_df["execution_success"].apply(lambda x: "✓ Yes" if x == 1 else "✗ No")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Showing {len(display_df)} of {len(df)} logged actions.")


# ─── VIEW 2: Mined Macros ─────────────────────────────────────────────────────

elif view == "💡 Mined Macros":
    st.title("💡 Candidate Macro Discovery")
    st.caption("Frequent itemsets and association rules discovered via FP-Growth mining.")

    if not os.path.exists(DB_PATH):
        st.warning(f"Database not found at `{DB_PATH}`. Run Lychee to generate logs.")
        st.stop()

    miner = PatternMiner(db_path=DB_PATH)
    sessions = miner.load_sessions()

    if len(sessions) < 2:
        st.info("Not enough usage data yet to suggest macros — use Lychee more and check back.")
        st.stop()

    # Mine live on view load
    itemsets = miner.mine_frequent_itemsets(min_support=0.20)
    rules = miner.mine_association_rules(itemsets=itemsets, min_confidence=0.50)
    macros = miner.suggest_macros(rules=rules, top_n=6, min_lift=1.2)

    # Top Overview Metrics
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Total Sessions Mined", len(sessions))
    with m_col2:
        st.metric("Frequent Itemsets Found", len(itemsets))
    with m_col3:
        st.metric("Macro Candidates", len(macros))

    st.markdown("---")

    if not macros:
        st.info("Not enough usage data yet to suggest macros — use Lychee more and check back.")
    else:
        st.subheader(f"Discovered Macro Suggestions ({len(macros)})")
        st.caption("High-lift co-occurring action sequences ready for workflow automation.")

        for i, macro in enumerate(macros, 1):
            with st.expander(f"🎯 Macro {i}: {macro['suggested_name']}", expanded=(i <= 2)):
                triggers = macro["trigger_actions"]
                suggested = macro["suggested_action"]
                triggers_str = " + ".join([f"`{t}`" for t in triggers])
                suggested_str = f"`{suggested}`" if isinstance(suggested, str) else ", ".join([f"`{s}`" for s in suggested])

                st.markdown(f"**When you perform:** {triggers_str}")
                st.markdown(f"**Lychee suggests:** {suggested_str}")

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Support", f"{macro['support'] * 100:.1f}%")
                with c2:
                    st.metric("Confidence", f"{macro['confidence'] * 100:.1f}%")
                with c3:
                    st.metric("Lift", f"{macro['lift']:.2f}x")


# ─── VIEW 3: Failure Log ──────────────────────────────────────────────────────

elif view == "⚠️ Failure Log":
    st.title("⚠️ Action Failure Analytics")
    st.caption("Breakdown of unparsed commands, security blocks, and execution failures.")

    if not os.path.exists(DB_PATH):
        st.warning(f"Database not found at `{DB_PATH}`. Run Lychee to generate logs.")
        st.stop()

    conn = get_db_connection()
    failures_df = pd.read_sql_query(
        """
        SELECT id, session_id, timestamp, raw_text, failure_reason, details
        FROM failure_logs
        ORDER BY id DESC
        """,
        conn,
    )
    conn.close()

    if failures_df.empty:
        st.success("🎉 No failure logs found! All commands executed cleanly.")
        st.stop()

    # Failure Overview Metrics
    fail_counts = failures_df["failure_reason"].value_counts()
    most_common_fail = fail_counts.index[0] if not fail_counts.empty else "N/A"

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Failures Logged", len(failures_df))
    with col2:
        st.metric("Most Common Failure Reason", most_common_fail)

    st.markdown("---")

    # Bar chart of failure reasons
    st.subheader("Distribution of Failure Reasons")
    chart_df = fail_counts.rename_axis("failure_reason").reset_index(name="count")
    st.bar_chart(chart_df.set_index("failure_reason"))

    st.markdown("---")

    # Recent Failures Table
    st.subheader("Recent Failure Entries")
    st.dataframe(
        failures_df[["timestamp", "raw_text", "failure_reason", "details"]],
        use_container_width=True,
        hide_index=True,
    )
