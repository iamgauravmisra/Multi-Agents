import html
import os
import time
import streamlit as st
from dotenv import load_dotenv

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Load env vars (.env locally, st.secrets on Streamlit Cloud) ───────────────
load_dotenv()
try:
    for _key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"):
        if not os.getenv(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

_missing = []
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    _missing.append("GEMINI_API_KEY")
if not os.getenv("TAVILY_API_KEY"):
    _missing.append("TAVILY_API_KEY")

if _missing:
    st.error(
        f"Missing required API key(s): {', '.join(_missing)}.\n\n"
        "On **Streamlit Community Cloud**, open **Manage app → Settings → Secrets** and add:\n"
        "```toml\n"
        'GEMINI_API_KEY = "your-gemini-api-key"\n'
        'TAVILY_API_KEY = "your-tavily-api-key"\n'
        "```\n"
        "Locally, add them to your `.env` file."
    )
    st.stop()

from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

# ── Custom CSS (Light Theme) ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #0f172a;
}

.stApp {
    background-color: #f8fafc;
    background-image:
        radial-gradient(ellipse 75% 45% at 15% -5%, rgba(79, 70, 229, 0.09) 0%, transparent 60%),
        radial-gradient(ellipse 65% 45% at 85% 5%, rgba(14, 165, 233, 0.08) 0%, transparent 55%),
        radial-gradient(ellipse 70% 40% at 50% 105%, rgba(16, 185, 129, 0.06) 0%, transparent 60%);
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1200px; }

/* ── Typography inside native markdown ── */
.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #334155 !important;
    line-height: 1.75;
    font-size: 0.98rem;
}
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    font-family: 'Syne', sans-serif !important;
    color: #0f172a !important;
    letter-spacing: -0.02em;
    margin-top: 1.4rem;
    margin-bottom: 0.6rem;
}
.stMarkdown strong { color: #0f172a !important; }
.stMarkdown a { color: #4f46e5 !important; text-decoration: none; font-weight: 500; }
.stMarkdown a:hover { text-decoration: underline; }
.stMarkdown hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.5rem 0; }
.stMarkdown code {
    background: #f1f5f9 !important;
    color: #4338ca !important;
    padding: 0.15rem 0.4rem;
    border-radius: 5px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85em;
}
.stMarkdown blockquote {
    border-left: 3px solid #6366f1;
    background: #f8fafc;
    padding: 0.6rem 1rem;
    border-radius: 0 8px 8px 0;
    color: #475569 !important;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.8rem 0 2rem;
    position: relative;
}
.hero-eyebrow {
    display: inline-block;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4f46e5;
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    margin-bottom: 1.1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.6rem, 5.5vw, 4.6rem);
    font-weight: 800;
    line-height: 1.04;
    letter-spacing: -0.03em;
    color: #0f172a;
    margin: 0 0 0.9rem;
}
.hero h1 span {
    background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 1.05rem;
    font-weight: 400;
    color: #475569;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.65;
}

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #cbd5e1, transparent);
    margin: 1.8rem 0;
}

/* ── Native bordered containers (cards) ── */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 16px !important;
    padding: 1.4rem 1.6rem !important;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.04) !important;
    margin-bottom: 1rem !important;
}

/* ── Streamlit input overrides ── */
.stTextInput > div > div > input {
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    color: #0f172a !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
    transition: border-color 0.2s, box-shadow 0.2s, background 0.2s !important;
}
.stTextInput > div > div > input::placeholder {
    color: #94a3b8 !important;
}
.stTextInput > div > div > input:focus {
    background: #ffffff !important;
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14) !important;
}
.stTextInput > label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: #4f46e5 !important;
    font-weight: 500 !important;
}

/* ── Primary Button ── */
button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important;
    color: #ffffff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.03em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.72rem 2rem !important;
    cursor: pointer !important;
    transition: transform 0.15s, box-shadow 0.15s, opacity 0.15s !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.28) !important;
}
button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 22px rgba(79, 70, 229, 0.36) !important;
    opacity: 0.96 !important;
}
button[kind="primary"]:active {
    transform: translateY(0) !important;
}

/* ── Secondary Pill Buttons (Examples) ── */
button[kind="secondary"] {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 999px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 0.35rem 0.85rem !important;
    transition: border-color 0.15s, background 0.15s, color 0.15s !important;
}
button[kind="secondary"]:hover {
    border-color: #4f46e5 !important;
    background: #eef2ff !important;
    color: #4338ca !important;
}

/* ── Download Button ── */
.stDownloadButton > button {
    background: #ffffff !important;
    color: #4f46e5 !important;
    border: 1px solid #c7d2fe !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.55rem 1.2rem !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    transition: background 0.15s, border-color 0.15s !important;
}
.stDownloadButton > button:hover {
    background: #eef2ff !important;
    border-color: #4f46e5 !important;
}

/* ── Pipeline step cards ── */
.step-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 0.85rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    transition: border-color 0.25s, background 0.25s;
}
.step-card.active {
    border-color: #a5b4fc;
    background: #f5f7ff;
}
.step-card.done {
    border-color: #a7f3d0;
    background: #f0fdf9;
}
.step-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    border-radius: 14px 0 0 14px;
    background: #cbd5e1;
    transition: background 0.25s;
}
.step-card.active::before { background: #4f46e5; }
.step-card.done::before   { background: #059669; }

.step-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.2rem;
}
.step-num {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #4f46e5;
    background: #eef2ff;
    padding: 0.15rem 0.45rem;
    border-radius: 6px;
}
.step-card.done .step-num {
    color: #047857;
    background: #d1fae5;
}
.step-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: #0f172a;
}
.step-desc {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 0.25rem;
}
.step-status {
    margin-left: auto;
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
}
.status-waiting { color: #64748b; background: #f1f5f9; }
.status-running { color: #4338ca; background: #e0e7ff; }
.status-done    { color: #047857; background: #d1fae5; }

/* ── Result panels inside expanders ── */
.result-panel {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.3rem 1.5rem;
}
.result-panel-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #4f46e5;
    margin-bottom: 0.85rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #e2e8f0;
}
.result-content {
    font-size: 0.9rem;
    line-height: 1.75;
    color: #334155;
    white-space: pre-wrap;
    font-family: 'DM Sans', sans-serif;
}

/* ── Panel header badges ── */
.panel-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.panel-label.indigo {
    color: #4338ca;
    border-bottom: 1px solid #e0e7ff;
}
.panel-label.green {
    color: #047857;
    border-bottom: 1px solid #d1fae5;
}

/* ── Expander styling ── */
div[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03) !important;
    margin-bottom: 0.75rem !important;
}
div[data-testid="stExpander"] summary {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: #334155 !important;
    letter-spacing: 0.06em !important;
}
div[data-testid="stExpander"] summary:hover {
    color: #4f46e5 !important;
}

/* ── Spinner ── */
.stSpinner > div { color: #4f46e5 !important; }

/* ── Section heading ── */
.section-heading {
    font-family: 'Syne', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 1rem;
}
.try-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    color: #64748b;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 0.6rem 0 0.5rem;
}

/* ── Footer notice ── */
.notice {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #64748b;
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.06em;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_text(content) -> str:
    """Normalize string or structured content block lists into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def step_card(num: str, title: str, state: str, desc: str = ""):
    status_map = {
        "waiting": ("WAITING", "status-waiting"),
        "running": ("● RUNNING", "status-running"),
        "done":    ("✓ DONE",   "status-done"),
    }
    label, cls = status_map.get(state, ("", ""))
    card_cls = {"running": "active", "done": "done"}.get(state, "")
    desc_html = f"<div class='step-desc'>{desc}</div>" if desc else ""
    st.markdown(f"""
    <div class="step-card {card_cls}">
        <div class="step-header">
            <span class="step-num">{num}</span>
            <span class="step-title">{title}</span>
            <span class="step-status {cls}">{label}</span>
        </div>
        {desc_html}
    </div>
    """, unsafe_allow_html=True)


def set_example_topic(example_text: str):
    st.session_state.topic_input = example_text


# ── Session state init ────────────────────────────────────────────────────────
for key in ("results", "running", "done"):
    if key not in st.session_state:
        st.session_state[key] = {} if key == "results" else False


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Multi-Agent AI System</div>
    <h1>Research<span>Mind</span></h1>
    <p class="hero-sub">
        Four specialized AI agents collaborate — searching, scraping, writing,
        and critiquing — to deliver a polished research report on any topic.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    st.markdown('<div class="section-heading">Start Research</div>', unsafe_allow_html=True)
    with st.container(border=True):
        topic = st.text_input(
            "Research Topic",
            placeholder="e.g. Quantum computing breakthroughs in 2025",
            key="topic_input",
            label_visibility="visible",
        )
        run_btn = st.button("⚡  Run Research Pipeline", type="primary", use_container_width=True)

    st.markdown('<div class="try-label">Try an example →</div>', unsafe_allow_html=True)
    examples = ["LLM agents 2025", "CRISPR gene editing", "Fusion energy progress"]
    ex_cols = st.columns(len(examples))
    for idx, ex in enumerate(examples):
        with ex_cols[idx]:
            st.button(
                ex,
                key=f"example_{idx}",
                type="secondary",
                use_container_width=True,
                on_click=set_example_topic,
                args=(ex,),
            )

with col_pipeline:
    st.markdown('<div class="section-heading">Pipeline</div>', unsafe_allow_html=True)

    r = st.session_state.results

    def s(step):
        if not r:
            return "waiting"
        steps = ["search", "reader", "writer", "critic"]
        if step in r:
            return "done"
        if st.session_state.running:
            for k in steps:
                if k not in r:
                    return "running" if k == step else "waiting"
        return "waiting"

    step_card("01", "Search Agent",  s("search"), "Gathers recent web information")
    step_card("02", "Reader Agent",  s("reader"), "Scrapes & extracts deep content")
    step_card("03", "Writer Chain",  s("writer"), "Drafts the full research report")
    step_card("04", "Critic Chain",  s("critic"), "Reviews & scores the report")


# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        st.session_state.results = {}
        st.session_state.running = True
        st.session_state.done = False
        st.rerun()

if st.session_state.running and not st.session_state.done:
    results = {}
    topic_val = st.session_state.topic_input

    # ── Step 1: Search ──
    with st.spinner("🔍  Search Agent is working…"):
        search_agent = build_search_agent()
        sr = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic_val}")]
        })
        results["search"] = extract_text(sr["messages"][-1].content)
        st.session_state.results = dict(results)

    # ── Step 2: Reader ──
    with st.spinner("📄  Reader Agent is scraping top resources…"):
        reader_agent = build_reader_agent()
        rr = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic_val}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{results['search'][:800]}"
            )]
        })
        results["reader"] = extract_text(rr["messages"][-1].content)
        st.session_state.results = dict(results)

    # ── Step 3: Writer ──
    with st.spinner("✍️  Writer is drafting the report…"):
        research_combined = (
            f"SEARCH RESULTS:\n{results['search']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
        )
        results["writer"] = writer_chain.invoke({
            "topic": topic_val,
            "research": research_combined
        })
        st.session_state.results = dict(results)

    # ── Step 4: Critic ──
    with st.spinner("🧐  Critic is reviewing the report…"):
        results["critic"] = critic_chain.invoke({
            "report": results["writer"]
        })
        st.session_state.results = dict(results)

    st.session_state.running = False
    st.session_state.done = True
    st.rerun()


# ── Results display ───────────────────────────────────────────────────────────
r = st.session_state.results

if r:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Results</div>', unsafe_allow_html=True)

    # Raw outputs in expanders
    if "search" in r:
        with st.expander("🔍 Search Results (raw)", expanded=False):
            safe_search = html.escape(r["search"])
            st.markdown(
                f'<div class="result-panel"><div class="result-panel-title">Search Agent Output</div>'
                f'<div class="result-content">{safe_search}</div></div>',
                unsafe_allow_html=True,
            )

    if "reader" in r:
        with st.expander("📄 Scraped Content (raw)", expanded=False):
            safe_reader = html.escape(r["reader"])
            st.markdown(
                f'<div class="result-panel"><div class="result-panel-title">Reader Agent Output</div>'
                f'<div class="result-content">{safe_reader}</div></div>',
                unsafe_allow_html=True,
            )

    # Final report
    if "writer" in r:
        with st.container(border=True):
            st.markdown('<div class="panel-label indigo">📝 Final Research Report</div>', unsafe_allow_html=True)
            st.markdown(r["writer"])

        # Download
        st.download_button(
            label="⬇  Download Report (.md)",
            data=r["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
        )

    # Critic feedback
    if "critic" in r:
        with st.container(border=True):
            st.markdown('<div class="panel-label green">🧐 Critic Feedback</div>', unsafe_allow_html=True)
            st.markdown(r["critic"])


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind · Powered by LangChain multi-agent pipeline · Built with Streamlit
</div>
""", unsafe_allow_html=True)
