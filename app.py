import streamlit as st
import pandas as pd
import plotly.express as px

from backend_core import analyze_document, chat_about_contract, generate_missing_clause_drafts

# ---------------- STREAMLIT PAGE CONFIG ----------------
st.set_page_config(
    page_title="LexiScan LLM 2.0 – Legal Risk Analyzer",
    layout="wide",
)

st.title("⚖️ LexiScan LLM 2.0 – AI-Powered Legal Document Risk Analyzer")
st.caption("Groq Llama-3 • Zero local models • Premium risk analytics dashboard")
st.markdown("---")

# ---------------- INPUT SECTION ----------------
with st.container():
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📄 Upload or Paste Contract")

        uploaded_file = st.file_uploader("Upload contract (.txt)", type=["txt"])

        default_text = (
            "ARTICLE 1. TERM\n\n"
            "This Agreement shall be effective as of January 1, 2024 and shall continue until December 31, 2025.\n\n"
            "ARTICLE 2. INDEMNITY\n\n"
            "The Licensor shall indemnify the Licensee against all losses, damages, costs and expenses, without any monetary cap.\n\n"
            "ARTICLE 3. TERMINATION\n\n"
            "Either party may terminate this Agreement upon ninety (90) days' prior written notice."
        )

        pasted_text = st.text_area(
            "Or paste contract text here:",
            value=default_text,
            height=260,
        )

        contract_text = ""
        if uploaded_file is not None:
            try:
                contract_text = uploaded_file.read().decode("utf-8")
            except Exception:
                contract_text = uploaded_file.read().decode("latin-1")
        elif pasted_text.strip():
            contract_text = pasted_text

        analyze_button = st.button("🔍 Analyze Document", type="primary")

    with col_right:
        st.subheader("How this works")
        st.markdown(
            """
            - 🔎 Clause-level risk analysis (Low / Medium / High)  
            - 💬 Natural-language explanations for each clause  
            - ✏️ Safer rewrite suggestions  
            - 🎯 Party-level risk exposure  
            - 📏 Benchmark comparison  
            - ❓ Missing clause detection  
            - 🤖 AI legal assistant  
            """
        )
        st.info("All analysis powered by Groq Llama-3 in the cloud. No local models used.")

# ---------------- MAIN ANALYSIS & SESSION STATE MANAGEMENT ----------------
if "clauses_df" not in st.session_state:
    st.session_state.clauses_df = None

# rate limit
if "run_count" not in st.session_state:
    st.session_state.run_count = 0

MAX_RUNS = 10
if st.session_state.run_count >= MAX_RUNS:
    st.error("⚠ Usage limit reached. Restart the app to continue.")
    st.stop()

# RUN ANALYSIS
if analyze_button and contract_text.strip():
    with st.spinner("Running LLM-powered risk analysis..."):
        try:
            results = analyze_document(contract_text)
            (
                st.session_state.clauses_df,
                st.session_state.overall_score,
                st.session_state.party_risk,
                st.session_state.summary_text,
                st.session_state.benchmarks,
                st.session_state.missing
            ) = results

            st.session_state.run_count += 1
        except Exception as e:
            st.error(f"Analysis failed: {e}")

# DISPLAY RESULTS
if st.session_state.clauses_df is not None:
    clauses_df = st.session_state.clauses_df
    overall_score = st.session_state.overall_score
    party_risk = st.session_state.party_risk
    summary_text = st.session_state.summary_text
    benchmarks = st.session_state.benchmarks
    missing = st.session_state.missing

    st.markdown("## 📊 Document Risk Overview")

    col1, col2 = st.columns([1, 2])

    with col1:
        if overall_score < 40:
            category = "Low"
        elif overall_score < 70:
            category = "Medium"
        else:
            category = "High"

        st.metric(
            label="Overall Risk Score",
            value=f"{overall_score:.1f}%",
            delta=f"Category: {category}",
        )

        st.subheader("🎯 Entity-Level Risk Exposure")
        if party_risk:
            party_df = pd.DataFrame(
                [{"Party": k.title(), "Total Risk Weight": v} for k, v in party_risk.items()]
            ).sort_values("Total Risk Weight", ascending=False)

            fig = px.bar(party_df, x="Party", y="Total Risk Weight", title="Risk Weight by Party")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No specific parties detected.")

    with col2:
        st.subheader("📝 Actionable Risk Summary")
        st.write(summary_text)

        # Benchmark results
        st.subheader("📏 Benchmark Comparison")
        for b in benchmarks:
            st.write(f"- {b}")

        # Missing clause detection
        st.subheader("❓ Missing Clauses")
        if missing:
            st.warning(", ".join(missing))

            if st.button("Generate Recommended Clauses"):
                with st.spinner("Generating clause suggestions..."):
                    result = generate_missing_clause_drafts(missing)
                    st.success(result["generated_clauses"])
        else:
            st.info("No major clauses appear to be missing.")

    st.markdown("---")
    st.subheader("📑 Clause-Level Analysis")

    display_df = clauses_df.copy()
    display_df["Clause"] = display_df["original_clause"]
    display_df["Parties"] = display_df["parties"]

    display_df = display_df[
        ["index", "section", "Clause", "risk_level", "reason", "rewrite", "Parties"]
    ].rename(
        columns={
            "index": "Idx",
            "section": "Section",
            "risk_level": "Risk Level",
            "reason": "Risk Explanation",
            "rewrite": "Safer Rewrite",
        }
    )

    st.dataframe(display_df, use_container_width=True, height=400)

elif analyze_button and not contract_text.strip():
    st.warning("Please upload or paste a contract first.")

# ---------------- SIDEBAR CHATBOT ----------------
st.sidebar.title("💬 AI Legal Assistant")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

sidebar_info = st.sidebar.empty()
sidebar_info.info("Ask questions based on the uploaded contract.")

user_q = st.sidebar.text_input("Your question:")

if st.sidebar.button("Ask"):
    if not contract_text.strip():
        st.sidebar.error("Upload or paste a document first.")
    elif not user_q.strip():
        st.sidebar.error("Enter a question.")
    else:
        with st.sidebar:
            with st.spinner("Processing..."):
                answer = chat_about_contract(
                    question=user_q,
                    contract_text=contract_text,
                    history=st.session_state.chat_history,
                )

        st.session_state.chat_history.append({"role": "user", "content": user_q})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

if st.session_state.chat_history:
    st.sidebar.markdown("---")
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.sidebar.markdown(f"**You:** {msg['content']}")
        else:
            st.sidebar.markdown(f"**AI:** {msg['content']}")
