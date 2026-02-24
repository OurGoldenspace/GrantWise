"""
app.py — GrantWise Atlantic
AI-powered funding navigator for Atlantic Canadian small businesses.
"""

import streamlit as st
from sentence_transformers import SentenceTransformer

from embeddings.embed import MODEL_NAME
from genai.matcher import run_matching_pipeline
from genai.qa import answer_followup
from ml.visualize import (
    render_corpus_stats,
    render_umap_plot,
    render_category_chart,
    render_wordcloud,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title            = "GrantWise Atlantic",
    page_icon             = "🏔️",
    layout                = "centered",
    initial_sidebar_state = "auto"
)

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { max-width: 780px; }
    .stButton > button {
        background-color: #1a5276;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        border: none;
        width: 100%;
    }
    .stButton > button:hover { background-color: #154360; }
    .disclaimer {
        background: #fef9e7;
        border: 1px solid #f9ca24;
        border-radius: 6px;
        padding: 0.7rem 1rem;
        font-size: 0.85rem;
        color: #7d6608;
        margin-top: 1rem;
    }
    h1 { color: #1a5276; }
    h2 { color: #1a5276; }
    h3 { color: #2c3e50; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "page":         "home",
        "profile":      {},
        "results":      None,
        "chunks":       [],
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(MODEL_NAME)

def go_to(page: str):
    st.session_state.page = page
    st.rerun()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏔️ GrantWise Atlantic")
    st.markdown("---")
    if st.button("🏠 Home"):
        go_to("home")
    if st.button("🔍 Find My Programs"):
        go_to("intake")
    if st.button("📊 Funding Insights"):
        go_to("insights")
    st.markdown("---")
    st.markdown("*Covering NB · NS · PEI · NL*")
    st.markdown("*Powered by ACOA, BDC, IRAP & more*")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("# 🏔️ GrantWise Atlantic")
    st.markdown("### Find the right funding for your business — in minutes.")
    st.markdown("""
Atlantic Canada has dozens of funding programs for small businesses.
Finding the right ones — and figuring out if you qualify — is time-consuming and confusing.

**GrantWise Atlantic** asks you a few plain-language questions about your business,
then searches through government funding documents to surface the programs most relevant to you.

---
""")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**🔍 Smart Matching**\n\nAI finds programs relevant to your specific situation")
    with col2:
        st.markdown("**📋 Plain Language**\n\nNo bureaucratic jargon — just clear explanations")
    with col3:
        st.markdown("**💬 Ask Anything**\n\nFollow-up Q&A grounded in real program documents")

    st.markdown("---")
    st.markdown("**Covers programs from:**")
    st.markdown("🇨🇦 ACOA · BDC · NRC IRAP &nbsp;&nbsp; 🌲 New Brunswick · 🦞 Nova Scotia · 🥔 PEI · 🌊 Newfoundland & Labrador")
    st.markdown("")
    if st.button("Find My Programs →"):
        go_to("intake")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: INTAKE
# ══════════════════════════════════════════════════════════════════════════════
def page_intake():
    st.markdown("# 🏔️ GrantWise Atlantic")
    st.markdown("### Tell us about your business")
    st.markdown("Answer 5 quick questions — takes about 2 minutes.")
    st.markdown("---")

    with st.form("intake_form"):
        st.markdown("**1. Describe your business in a sentence or two.**")
        description = st.text_area(
            label            = "description",
            label_visibility = "collapsed",
            placeholder      = "e.g. I run a small bakery in Moncton with 3 employees. We make artisan bread and sell at local farmers markets.",
            height           = 100,
        )
        st.markdown("---")

        st.markdown("**2. Which province is your business located in?**")
        province = st.selectbox(
            label            = "province",
            label_visibility = "collapsed",
            options          = [
                "Select your province...",
                "New Brunswick",
                "Nova Scotia",
                "Prince Edward Island",
                "Newfoundland and Labrador",
            ]
        )
        st.markdown("---")

        st.markdown("**3. What do you need funding for?**")
        funding_purpose = st.selectbox(
            label            = "funding_purpose",
            label_visibility = "collapsed",
            options          = [
                "Select the main purpose...",
                "Equipment or machinery purchase",
                "Business expansion or renovation",
                "Hiring and training staff",
                "Research and development",
                "Export market development",
                "Marketing and sales",
                "Starting a new business",
                "Technology adoption",
                "Other / Not sure",
            ]
        )
        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**4. How long have you been in business?**")
            business_age = st.selectbox(
                label            = "business_age",
                label_visibility = "collapsed",
                options          = [
                    "Select...",
                    "Pre-launch (not started yet)",
                    "Less than 1 year",
                    "1–2 years",
                    "3–5 years",
                    "6+ years",
                ]
            )
        with col2:
            st.markdown("**5. How many employees do you have?**")
            employee_count = st.selectbox(
                label            = "employee_count",
                label_visibility = "collapsed",
                options          = [
                    "Select...",
                    "Just me (1)",
                    "2–4 employees",
                    "5–19 employees",
                    "20–99 employees",
                    "100+ employees",
                ]
            )
        st.markdown("---")

        st.markdown("**Does any of the following apply? (optional)**")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            women_owned      = st.checkbox("Women-owned")
            indigenous_owned = st.checkbox("Indigenous-owned")
        with col_b:
            youth      = st.checkbox("Youth entrepreneur")
            francophone = st.checkbox("Francophone business")
        with col_c:
            rural      = st.checkbox("Rural location")
            black_owned = st.checkbox("Black-owned")

        st.markdown("")
        submitted = st.form_submit_button("Find My Programs →")

    if submitted:
        errors = []
        if not description.strip():
            errors.append("Please describe your business.")
        if province == "Select your province...":
            errors.append("Please select your province.")
        if funding_purpose == "Select the main purpose...":
            errors.append("Please select what you need funding for.")
        if business_age == "Select...":
            errors.append("Please select how long you've been in business.")
        if employee_count == "Select...":
            errors.append("Please select your employee count.")

        if errors:
            for e in errors:
                st.error(e)
        else:
            province_map = {
                "New Brunswick":             "NB",
                "Nova Scotia":               "NS",
                "Prince Edward Island":      "PEI",
                "Newfoundland and Labrador": "NL",
            }
            designations = []
            if women_owned:      designations.append("Women-owned")
            if indigenous_owned: designations.append("Indigenous-owned")
            if youth:            designations.append("Youth entrepreneur")
            if francophone:      designations.append("Francophone")
            if rural:            designations.append("Rural location")
            if black_owned:      designations.append("Black-owned")

            st.session_state.profile = {
                "description":    description.strip(),
                "province":       province_map[province],
                "province_label": province,
                "funding_purpose": funding_purpose,
                "business_age":   business_age,
                "employee_count": employee_count,
                "designations":   designations,
            }
            st.session_state.results      = None
            st.session_state.chunks       = []
            st.session_state.chat_history = []
            go_to("results")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RESULTS
# ══════════════════════════════════════════════════════════════════════════════
def page_results():
    st.markdown("# 🏔️ GrantWise Atlantic")

    profile = st.session_state.profile
    st.markdown(f"""
**Your business:** {profile['description'][:120]}{'...' if len(profile['description']) > 120 else ''}
**Province:** {profile['province_label']} &nbsp;|&nbsp;
**Purpose:** {profile['funding_purpose']} &nbsp;|&nbsp;
**In business:** {profile['business_age']}
""")
    st.markdown("---")

    if st.session_state.results is None:
        with st.spinner("🔍 Searching funding programs and generating recommendations... (1–2 minutes)"):
            try:
                results, chunks = run_matching_pipeline(profile)
                st.session_state.results = results
                st.session_state.chunks  = chunks
            except TimeoutError as e:
                st.error(f"⏱️ {e}")
                st.stop()
            except ConnectionError as e:
                st.error(f"🔌 {e}")
                st.stop()
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

    st.markdown("### 📋 Your Funding Matches")
    st.markdown(st.session_state.results)

    st.markdown("""
<div class="disclaimer">
⚠️ <strong>Important:</strong> This tool provides general guidance only based on publicly
available documents. Always verify eligibility directly with the funding organization
before applying. Program details may change — contact funders for the most current information.
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 💬 Ask a Follow-Up Question")
    st.markdown("Have questions about eligibility, timelines, or how to apply?")

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['content']}")
        else:
            st.markdown(f"**GrantWise:** {msg['content']}")
            st.markdown("")

    with st.form("qa_form", clear_on_submit=True):
        question = st.text_input(
            label            = "question",
            label_visibility = "collapsed",
            placeholder      = "e.g. Can I apply if I've already started the project?",
        )
        ask = st.form_submit_button("Ask →")

    if ask and question.strip():
        with st.spinner("💭 Looking that up..."):
            try:
                model  = load_model()
                answer = answer_followup(
                    question             = question,
                    profile              = profile,
                    conversation_history = st.session_state.chat_history,
                    model                = model,
                )
                st.session_state.chat_history.append({"role": "user",      "content": question})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as e:
                st.error(f"Could not get an answer: {e}")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Start Over"):
            st.session_state.results      = None
            st.session_state.chunks       = []
            st.session_state.chat_history = []
            st.session_state.profile      = {}
            go_to("home")
    with col2:
        if st.button("✏️ Edit My Profile"):
            st.session_state.results      = None
            st.session_state.chunks       = []
            st.session_state.chat_history = []
            go_to("intake")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
def page_insights():
    st.markdown("# 🏔️ GrantWise Atlantic")
    st.markdown("### 📊 Funding Landscape Insights")
    st.markdown("Explore the funding program corpus powering GrantWise Atlantic.")
    st.markdown("---")

    render_corpus_stats()
    st.markdown("---")
    render_umap_plot()
    st.markdown("---")
    render_category_chart()
    st.markdown("---")
    render_wordcloud()
    st.markdown("---")

    st.markdown("""
<div class="disclaimer">
📋 <strong>About this data:</strong> GrantWise Atlantic indexes publicly available
funding program pages from ACOA, BDC, NRC IRAP, Opportunities NB, Invest Nova Scotia,
PEI government, and NL government sources.
Always verify program details directly with the funding organization.
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    if st.button("← Back to Home"):
        go_to("home")


# ══════════════════════════════════════════════════════════════════════════════
# ROUTER — must come after all page functions are defined
# ══════════════════════════════════════════════════════════════════════════════
page = st.session_state.page

if page == "home":
    page_home()
elif page == "intake":
    page_intake()
elif page == "results":
    page_results()
elif page == "insights":
    page_insights()
else:
    page_home()