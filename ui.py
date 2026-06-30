"""
Essay Coherence Checker — Streamlit UI (Creative Edition)

Run:
    streamlit run ui.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from utils import (
    build_embeddings,
    compute_consecutive_similarities,
    evaluate_coherence,
    split_into_sentences,
    write_results_to_file,
)

# ─────────────────────────────────────────────
#  Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Coherence Craft | Essay Coherence Checker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Global CSS — Dark Glassmorphic Theme
# ─────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Root & Body ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0f1a !important;
    color: #e2e8f0 !important;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Main container ── */
.block-container {
    padding: 2rem 2.5rem 3rem 2.5rem !important;
    max-width: 1200px;
}

/* ── App Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a1f3a 0%, #0f1729 40%, #121827 100%);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2.5rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(99,102,241,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: -40px;
    width: 160px; height: 160px;
    background: radial-gradient(circle, rgba(139,92,246,0.14) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #a78bfa, #6366f1, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem 0;
}
.hero-sub {
    font-size: 1.05rem;
    color: #94a3b8;
    font-weight: 400;
    letter-spacing: 0.01em;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #0d1117 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.15) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.2rem !important;
}
.sidebar-logo {
    font-size: 1.5rem;
    font-weight: 700;
    color: #a78bfa;
    margin-bottom: 1.8rem;
    letter-spacing: -0.02em;
}
.sidebar-section {
    font-size: 0.72rem;
    font-weight: 600;
    color: #6366f1;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin: 1.5rem 0 0.5rem 0;
}

/* ── Streamlit native widgets ── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(30,35,60,0.8) !important;
    border: 1px solid rgba(99,102,241,0.35) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
[data-testid="stSlider"] { padding: 0.2rem 0; }
[data-testid="stTextArea"] > div > textarea {
    background: rgba(17,24,39,0.95) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem !important;
    resize: vertical;
    transition: border-color 0.2s ease;
}
[data-testid="stTextArea"] > div > textarea:focus {
    border-color: rgba(99,102,241,0.7) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.45) !important;
}
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #0f9d6d, #059669) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(5,150,105,0.3) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stDownloadButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(5,150,105,0.45) !important;
}

/* ── Score Card ── */
.score-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #1a1f3a 100%);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 18px;
    padding: 1.8rem 2rem;
    margin: 1rem 0;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.score-ring {
    font-size: 2.8rem;
    font-weight: 800;
    color: #a78bfa;
    font-family: 'JetBrains Mono', monospace;
    min-width: 90px;
    text-align: center;
}
.score-ring-sub {
    font-size: 0.85rem;
    color: #6366f1;
    font-weight: 600;
    text-align: center;
    letter-spacing: 0.04em;
}
.score-info-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.2rem;
}
.score-info-value {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
}

/* ── Sentence Cards ── */
.sent-card {
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin: 0.65rem 0;
    border-left: 4px solid transparent;
    font-size: 0.93rem;
    line-height: 1.6;
    backdrop-filter: blur(8px);
    transition: transform 0.15s ease;
}
.sent-card:hover { transform: translateX(3px); }
.sent-high {
    background: rgba(16, 185, 129, 0.1);
    border-left-color: #10b981;
}
.sent-medium {
    background: rgba(245, 158, 11, 0.1);
    border-left-color: #f59e0b;
}
.sent-low {
    background: rgba(239, 68, 68, 0.1);
    border-left-color: #ef4444;
}
.sent-neutral {
    background: rgba(99, 102, 241, 0.08);
    border-left-color: #6366f1;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    margin-left: 0.5rem;
    vertical-align: middle;
}
.badge-high { background: rgba(16,185,129,0.2); color: #34d399; }
.badge-medium { background: rgba(245,158,11,0.2); color: #fbbf24; }
.badge-low { background: rgba(239,68,68,0.2); color: #f87171; }
.badge-start { background: rgba(99,102,241,0.2); color: #a78bfa; }
.sent-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #6366f1;
    font-weight: 600;
}
.sent-sim {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 0.3rem;
}
.sent-text { color: #cbd5e1; font-weight: 400; }

/* ── Section Headers ── */
.section-header {
    font-size: 1.0rem;
    font-weight: 700;
    color: #a78bfa;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 2rem 0 1rem 0;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(to right, rgba(99,102,241,0.4), transparent);
}

/* ── Chart container ── */
.chart-wrap {
    background: rgba(17,24,39,0.6);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}

/* ── Metric pills ── */
.metric-row {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin: 1.2rem 0;
}
.metric-pill {
    background: rgba(30,35,60,0.8);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 12px;
    padding: 0.9rem 1.3rem;
    flex: 1;
    min-width: 140px;
    text-align: center;
}
.metric-pill-value {
    font-size: 1.5rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: #a78bfa;
}
.metric-pill-label {
    font-size: 0.72rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: rgba(17,24,39,0.5) !important;
    border: 2px dashed rgba(99,102,241,0.3) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}

/* ── Alert / info boxes ── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d0f1a; }
::-webkit-scrollbar-thumb { background: #6366f1; border-radius: 10px; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='sidebar-logo'>🧠 Coherence<br>Craft</div>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("<div class='sidebar-section'>⚙️ Settings</div>", unsafe_allow_html=True)
    method = st.selectbox(
        "Embedding Model",
        options=["bert", "tfidf"],
        index=0,
        help="**BERT** (default): Semantic, context-aware analysis using sentence-transformers.\n\n**TF-IDF**: Lightweight, keyword-frequency-based analysis.",
    )
    threshold = st.slider(
        "Low-Coherence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=config.DEFAULT_THRESHOLD,
        step=0.05,
        help="Sentence transitions scoring **below** this value are flagged as low coherence.",
    )

    st.markdown("<div class='sidebar-section'>📄 Input Source</div>", unsafe_allow_html=True)
    input_mode = st.radio(
        "Input Mode",
        ["✏️ Text Editor", "📁 Upload File"],
        label_visibility="collapsed",
    )

    st.markdown("<div class='sidebar-section'>ℹ️ About</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style='font-size:0.78rem;color:#64748b;line-height:1.7;'>
        Coherence Craft uses AI-powered semantic similarity to evaluate how well your writing flows from sentence to sentence.<br><br>
        Built with Python · NLP · Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
#  Hero Banner
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class='hero-banner'>
        <div class='hero-title'>Coherence Craft</div>
        <div class='hero-sub'>
            🧠 AI-powered sentence-level coherence analysis for essays, articles & documents
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Input Section
# ─────────────────────────────────────────────
st.markdown("<div class='section-header'>📝 Input Text</div>", unsafe_allow_html=True)

text = ""
if input_mode == "✏️ Text Editor":
    text = st.text_area(
        "Paste your essay or paragraph below",
        height=200,
        placeholder="Students need good study habits to perform well in exams. Reading notes every day helps improve memory and understanding...",
        label_visibility="collapsed",
    )
else:
    uploaded = st.file_uploader(
        "Upload a plain-text file",
        type=["txt", "md"],
        label_visibility="collapsed",
    )
    if uploaded:
        text = uploaded.read().decode("utf-8", errors="ignore")
        st.info(f"📄 **{uploaded.name}** loaded — {len(text)} characters", icon="✅")
        with st.expander("Preview uploaded content"):
            st.code(text[:1000] + ("..." if len(text) > 1000 else ""), language=None)

col_btn, col_clear = st.columns([1, 5])
with col_btn:
    analyze = st.button("⚡ Analyze", use_container_width=True)

# ─────────────────────────────────────────────
#  Analysis Logic
# ─────────────────────────────────────────────
if analyze:
    if not text.strip():
        st.warning("Please provide some text first.", icon="⚠️")
        st.stop()

    sentences = split_into_sentences(text)
    if len(sentences) < 2:
        st.warning("Provide at least **2 sentences** for coherence analysis.", icon="⚠️")
        st.stop()

    with st.spinner("🔮 Running analysis..."):
        embeddings = build_embeddings(sentences, method=method)
        similarities = compute_consecutive_similarities(embeddings)
        sentence_scores, avg_similarity, normalized_score, threshold_pass_pct = (
            evaluate_coherence(sentences, similarities, threshold=threshold)
        )

    # ── Score Color ──
    if normalized_score >= 70:
        score_color = "#10b981"
        score_label = "Good"
    elif normalized_score >= 50:
        score_color = "#f59e0b"
        score_label = "Fair"
    else:
        score_color = "#ef4444"
        score_label = "Poor"

    # ─────────────────────────────────────────
    #  Overall Score Card
    # ─────────────────────────────────────────
    st.markdown("<div class='section-header'>🏆 Overall Score</div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class='score-card'>
            <div>
                <div class='score-ring' style='color:{score_color};'>{normalized_score}</div>
                <div class='score-ring-sub' style='color:{score_color};'>/ 100</div>
                <div style='font-size:0.72rem;color:#64748b;text-align:center;'>{score_label.upper()}</div>
            </div>
            <div style='flex:1;'>
                <div class='metric-row'>
                    <div class='metric-pill'>
                        <div class='metric-pill-value'>{avg_similarity:.4f}</div>
                        <div class='metric-pill-label'>Avg Similarity</div>
                    </div>
                    <div class='metric-pill'>
                        <div class='metric-pill-value'>{threshold_pass_pct:.0f}%</div>
                        <div class='metric-pill-label'>Above Threshold</div>
                    </div>
                    <div class='metric-pill'>
                        <div class='metric-pill-value'>{len(sentences)}</div>
                        <div class='metric-pill-label'>Sentences</div>
                    </div>
                    <div class='metric-pill'>
                        <div class='metric-pill-value'>{method.upper()}</div>
                        <div class='metric-pill-label'>Method</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─────────────────────────────────────────
    #  Similarity Chart
    # ─────────────────────────────────────────
    st.markdown("<div class='section-header'>📈 Similarity Flow Chart</div>", unsafe_allow_html=True)

    chart_sims = [s if s is not None else None for s in similarities]
    chart_data = {
        "Sentence #": list(range(1, len(sentences) + 1)),
        "Similarity Score": [s if s is not None else 0.0 for s in chart_sims],
    }
    df_chart = pd.DataFrame(chart_data).set_index("Sentence #")

    # Add threshold line as separate column
    df_chart["Threshold"] = threshold

    with st.container():
        st.markdown("<div class='chart-wrap'>", unsafe_allow_html=True)
        st.line_chart(
            df_chart,
            color=["#6366f1", "#ef4444"],
            height=220,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    #  Sentence-Level Results
    # ─────────────────────────────────────────
    st.markdown("<div class='section-header'>🔍 Sentence-Level Breakdown</div>", unsafe_allow_html=True)

    for i, item in enumerate(sentence_scores, start=1):
        if item.similarity_with_previous is None:
            card_class = "sent-neutral"
            badge_class = "badge-start"
            badge_text = "START"
            sim_display = "N/A"
        else:
            sim = item.similarity_with_previous
            sim_display = f"{sim:.4f}"
            if item.is_low_coherence:
                card_class = "sent-low"
                badge_class = "badge-low"
                badge_text = "LOW"
            elif sim < max(0.5, threshold + 0.15):
                card_class = "sent-medium"
                badge_class = "badge-medium"
                badge_text = "MEDIUM"
            else:
                card_class = "sent-high"
                badge_class = "badge-high"
                badge_text = "HIGH"

        st.markdown(
            f"""
            <div class='sent-card {card_class}'>
                <div>
                    <span class='sent-num'>#{i:02d}</span>
                    <span class='badge {badge_class}'>{badge_text}</span>
                </div>
                <div class='sent-text' style='margin-top:0.4rem;'>{item.sentence}</div>
                <div class='sent-sim'>Similarity with previous: <b style='color:#a78bfa;'>{sim_display}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ─────────────────────────────────────────
    #  Report Download
    # ─────────────────────────────────────────
    st.markdown("<div class='section-header'>💾 Export Report</div>", unsafe_allow_html=True)

    # Build the report content in-memory
    report_lines = [
        "Essay Coherence Checker — Analysis Report",
        "=" * 45,
        f"Method:                 {method.upper()}",
        f"Threshold:              {threshold}",
        f"Coherence Score:        {normalized_score}/100  ({score_label})",
        f"Average Similarity:     {avg_similarity:.4f}",
        f"Transitions ≥ Threshold:{threshold_pass_pct:.1f}%",
        f"Total Sentences:        {len(sentences)}",
        "",
        "─" * 45,
        "SENTENCE-LEVEL BREAKDOWN",
        "─" * 45,
    ]
    for i, item in enumerate(sentence_scores, start=1):
        if item.similarity_with_previous is None:
            sim_txt = "N/A (first sentence)"
            flag = ""
        else:
            sim_txt = f"{item.similarity_with_previous:.4f}"
            flag = " [LOW COHERENCE]" if item.is_low_coherence else ""

        report_lines += [
            f"Sentence {i}: {item.sentence}",
            f"  → Similarity: {sim_txt}{flag}",
            "",
        ]

    report_str = "\n".join(report_lines)
    report_bytes = report_str.encode("utf-8")

    col_dl1, col_dl2 = st.columns([1, 4])
    with col_dl1:
        st.download_button(
            label="⬇️ Download Report",
            data=report_bytes,
            file_name="coherence_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with col_dl2:
        st.markdown(
            "<div style='padding-top:0.7rem;font-size:0.82rem;color:#64748b;'>"
            "Download a plain-text summary of the full analysis for sharing or record-keeping."
            "</div>",
            unsafe_allow_html=True,
        )

else:
    # ── Placeholder when no analysis has run yet ──
    st.markdown(
        """
        <div style='
            text-align:center;
            padding: 4rem 2rem;
            background: rgba(17,24,39,0.5);
            border: 1px dashed rgba(99,102,241,0.3);
            border-radius: 20px;
            margin: 2rem 0;
        '>
            <div style='font-size:3.5rem;margin-bottom:1rem;'>🧠</div>
            <div style='font-size:1.3rem;font-weight:600;color:#a78bfa;margin-bottom:0.5rem;'>Ready to Analyze</div>
            <div style='color:#64748b;font-size:0.9rem;line-height:1.7;max-width:420px;margin:0 auto;'>
                Paste your essay or upload a text file in the panel above, then click
                <b style='color:#6366f1;'>⚡ Analyze</b> to see sentence-level coherence scores, 
                flow charts, and a downloadable report.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
