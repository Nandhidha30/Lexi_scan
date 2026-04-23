import os
import re
import json
from typing import List, Dict, Any, Tuple

import nltk
import pandas as pd
from nltk.tokenize import sent_tokenize
from dotenv import load_dotenv
from groq import Groq

# Download tokenizer (small, done once)
nltk.download("punkt", quiet=True)

# Load .env
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please set it in .env")

# Groq client (Llama-3)
groq_client = Groq(api_key=GROQ_API_KEY)
LLAMA_MODEL = "llama-3.1-8b-instant"

# Risk mapping
RISK_LEVELS = ["Low", "Medium", "High"]
RISK_VALUE_MAP = {"Low": 1, "Medium": 5, "High": 10}

# ------------ 1. CLAUSE & STRUCTURE EXTRACTION ------------

def extract_clauses(text: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Split contract into structured clauses.
    Returns:
        clauses: list of clause texts
        structured: list of dicts {section, text}
    """
    if not text or not text.strip():
        return [], []

    # Detect headings like "ARTICLE 1", "SECTION 2.1", etc.
    section_pattern = re.compile(
        r"^(?:ARTICLE|SECTION|CLAUSE)\s+[\d\.]+\s*[\w\s]*",
        re.MULTILINE | re.IGNORECASE,
    )

    current_section = "Preamble / General"
    clauses_with_structure = []

    # Split into paragraph-like chunks
    chunks = re.split(r"\n{2,}", text)


    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue

        # Update section if chunk is a heading
        if re.match(section_pattern, chunk):
            current_section = chunk.split("\n")[0]
            continue

        # Otherwise break into sentences
        try:
            sentences = sent_tokenize(chunk)
        except LookupError:
            sentences = chunk.split(". ")

        for s in sentences:
            clause = s.strip()
            if clause:
                clauses_with_structure.append(
                    {"section": current_section, "text": clause}
                )

    clauses = [c["text"] for c in clauses_with_structure]
    return clauses, clauses_with_structure

# ------------ 2. PARTY / ROLE EXTRACTION (LIGHTWEIGHT) ------------

PARTY_REGEX = re.compile(
    r"\b(Lessor|Lessee|Licensor|Licensee|Contractor|Client|Customer|Supplier|Vendor|Party A|Party B)\b",
    flags=re.IGNORECASE,
)

def extract_parties_simple(text: str) -> List[str]:
    """Regex-based party name extraction (no heavy NER)."""
    matches = PARTY_REGEX.findall(text)
    parties = sorted(set(m.strip() for m in matches))
    return parties

def annotate_parties_for_clauses(clauses: List[str]) -> List[List[str]]:
    """Return parties list per clause."""
    clause_parties = []
    for c in clauses:
        parties = extract_parties_simple(c)
        clause_parties.append(parties)
    return clause_parties

# ------------ 3. Llama-3 CLAUSE ANALYSIS (RISK + EXPLANATION + REWRITE) ------------

def _call_llama_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """
    Helper to call Llama-3 and parse JSON safely.
    """
    response = groq_client.chat.completions.create(
        model=LLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    raw = response.choices[0].message.content

    # Try to parse strict JSON; fallback to heuristic
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try to extract JSON-like substring
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                data = {}
        else:
            data = {}

    return data if isinstance(data, dict) else {}

def analyze_clause_with_llama(clause: str) -> Dict[str, Any]:
    """
    Uses Llama-3 to:
      - Classify risk (Low/Medium/High)
      - Explain risk
      - Suggest a safer rewrite
    Returns dict:
      {risk_level, reason, rewrite}
    """
    if not clause or not clause.strip():
        return {
            "risk_level": "Low",
            "reason": "Empty or invalid clause.",
            "rewrite": clause,
        }

    system_prompt = (
        "You are an expert contract lawyer and legal risk analyst. "
        "Given a single contract clause, you must:\n"
        "1. Classify its overall legal risk from the perspective of the party who is more exposed as exactly one of: Low, Medium, High.\n"
        "2. Explain briefly (2–3 sentences) why this clause has that risk level.\n"
        "3. Suggest a safer rewrite of the clause that reduces risk for the exposed party while keeping the commercial intent.\n\n"
        "Return your answer ONLY as strict JSON with keys: risk_level, reason, rewrite.\n"
        "Example:\n"
        "{\n"
        '  \"risk_level\": \"High\",\n'
        '  \"reason\": \"Unlimited indemnity and no cap on liability expose the Licensor to unbounded risk.\",\n'
        '  \"rewrite\": \"The Licensor shall indemnify the Licensee for direct damages only, subject to a monetary cap...\"\n'
        "}\n"
    )

    user_prompt = f"Clause:\n\"\"\"{clause}\"\"\""

    data = _call_llama_json(system_prompt, user_prompt)

    # Normalize fields
    rl = data.get("risk_level", "Medium")
    if isinstance(rl, str):
        rl_clean = rl.strip().title()
        if rl_clean not in RISK_LEVELS:
            rl_clean = "Medium"
    else:
        rl_clean = "Medium"

    reason = data.get("reason", "").strip()
    rewrite = data.get("rewrite", "").strip() or clause

    return {
        "risk_level": rl_clean,
        "reason": reason,
        "rewrite": rewrite,
    }

# ------------ 4. DOCUMENT-LEVEL ANALYSIS ------------

MAX_CLAUSES = 50  # safety limit
def analyze_document(text: str) -> Tuple[pd.DataFrame, float, Dict[str, int], str]:
    """
    Full backend pipeline:
      - Extract clauses
      - Analyze each clause with Llama-3
      - Compute overall risk score (0–100)
      - Aggregate risk per party
      - Generate a document-level summary using Llama-3
    """

    clauses, structured = extract_clauses(text)
    if not clauses:
        raise ValueError("No clauses extracted from the document.")

    # ---------- SAFETY LIMIT CHECK ----------
    if len(clauses) > MAX_CLAUSES:
        raise ValueError(
            f"⚠ Document too large: {len(clauses)} clauses detected. Limit is {MAX_CLAUSES}. "
            "Please upload a smaller section for analysis to avoid excessive API usage."
        )
    # ----------------------------------------

    parties_per_clause = annotate_parties_for_clauses(clauses)

    clause_rows = []
    total_weight = 0
    party_risk: Dict[str, int] = {}

    # Analyze each clause with LLM
    for i, clause in enumerate(clauses):
        llm_res = analyze_clause_with_llama(clause)
        risk_level = llm_res["risk_level"]
        reason = llm_res["reason"]
        rewrite = llm_res["rewrite"]

        weight = RISK_VALUE_MAP.get(risk_level, 0)
        total_weight += weight

        parties = parties_per_clause[i]
        for p in parties:
            key = p.lower()
            party_risk[key] = party_risk.get(key, 0) + weight

        row = {
            "index": i + 1,
            "section": structured[i]["section"],
            "original_clause": clause,
            "risk_level": risk_level,
            "reason": reason,
            "rewrite": rewrite,
            "parties": ", ".join(parties) if parties else "N/A",
            "weight": weight,
        }
        clause_rows.append(row)

    clauses_df = pd.DataFrame(clause_rows)

    max_score = len(clauses_df) * max(RISK_VALUE_MAP.values()) if not clauses_df.empty else 0
    overall_score = (total_weight / max_score * 100.0) if max_score > 0 else 0.0

    summary_text = generate_document_summary_with_llama(clauses_df)
    benchmarks = benchmark_contract(clauses)
    missing = detect_missing_clauses(text)


    return clauses_df, overall_score, party_risk, summary_text, benchmarks, missing


def generate_document_summary_with_llama(clauses_df: pd.DataFrame) -> str:
    """
    Use Llama-3 to generate a doc-level risk summary.
    """
    if clauses_df.empty:
        return "No clauses were analyzed. The document appears empty or unsupported."

    # Build a compact representation for the model
    lines = []
    for _, row in clauses_df.iterrows():
        lines.append(
            f"Clause {row['index']} (Section: {row['section']}, Risk: {row['risk_level']}): "
            f"{row['reason']} | Original: {row['original_clause']}"
        )

    joined = "\n".join(lines[:40])  # limit to avoid context overflow

    system_prompt = (
        "You are an expert legal counsel summarizing contract risk for a business stakeholder. "
        "You will be given several clauses, their risk levels, and brief reasons.\n"
        "Write a clear, structured summary that includes:\n"
        "1) Overall risk assessment of the contract.\n"
        "2) Top 3–5 key risk themes as bullet points.\n"
        "3) Practical negotiation or mitigation suggestions.\n"
        "Avoid overly technical legal jargon; be precise but readable."
    )

    user_prompt = f"Here are the clause analyses:\n{joined}\n\nNow provide the requested summary."

    response = groq_client.chat.completions.create(
        model=LLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=700,
    )

    text = response.choices[0].message.content.strip()
    return text

# ------------ 5. CONTRACT-AWARE CHAT ASSISTANT ------------

def chat_about_contract(question: str, contract_text: str, history: List[Dict[str, str]] = None) -> str:
    """
    Simple Q&A over the contract using Llama-3.
    history: list of dicts with {"role": "user"/"assistant", "content": "..."} (optional)
    """
    if not contract_text or not contract_text.strip():
        return "Please provide a contract document before asking questions."

    # Safety: truncate long contracts
    truncated_contract = contract_text[:15000]

    system_prompt = (
        "You are an AI legal assistant. Answer questions ONLY based on the contract text provided. "
        "If the contract is silent or unclear on something, explicitly say so. "
        "Do not provide formal legal advice; instead, explain what the contract appears to state in plain English."
    )

    messages = [{"role": "system", "content": system_prompt}]
    # Include contract as context
    messages.append(
        {
            "role": "user",
            "content": f"Here is the contract text to use as reference:\n\n{truncated_contract}",
        }
    )

    if history:
        for h in history:
            messages.append({"role": h["role"], "content": h["content"]})

    messages.append({"role": "user", "content": question})

    response = groq_client.chat.completions.create(
        model=LLAMA_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=600,
    )

    answer = response.choices[0].message.content.strip()
    return answer

# ---------------- BENCHMARKS & MISSING CLAUSE DETECTION ----------------

LEGAL_BENCHMARKS = {
    "termination_notice": 30,   # days
    "probation_months": 3,      # months
    "non_compete_months": 12,
}

REQUIRED_CLAUSES = [
    "non-compete",
    "dispute resolution",
    "governing law",
    "intellectual property",
    "confidentiality",
]


def benchmark_contract(clauses: List[str]) -> List[str]:
    """Simple rule-based benchmark comparison (no LLM cost)."""
    results = []

    # detect numeric patterns
    termination_days = None
    for c in clauses:
        if "terminate" in c.lower():
            m = re.search(r"(\d+)\s*day", c.lower())
            if m:
                termination_days = int(m.group(1))

    # compare benchmark
    if termination_days:
        if termination_days > LEGAL_BENCHMARKS["termination_notice"]:
            results.append(
                f"❌ Termination notice is {termination_days} days (Industry standard: {LEGAL_BENCHMARKS['termination_notice']} days)"
            )
        else:
            results.append("✔ Termination notice is within industry standards.")

    return results


def detect_missing_clauses(text: str) -> List[str]:
    """Check required clauses exist (no LLM cost)"""
    missing = []
    lower = text.lower()
    for rc in REQUIRED_CLAUSES:
        if rc not in lower:
            missing.append(rc)
    return missing


def generate_missing_clause_drafts(missing: List[str]) -> Dict[str, str]:
    """Creates missing clause suggestions using a single Groq call"""
    if not missing:
        return {}

    prompt = (
        "Write short clean legal clauses for these items as bullet points. "
        "Do NOT add explanations. Only write clauses:\n" + "\n".join(missing)
    )

    response = groq_client.chat.completions.create(
        model=LLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=600,
    )

    return {"generated_clauses": response.choices[0].message.content}


# ------------ 6. QUICK SELF-TEST (optional) ------------

if __name__ == "__main__":
    demo_text = """
ARTICLE 1. TERM

This Agreement shall be effective as of January 1, 2024 and shall continue until December 31, 2025.

ARTICLE 2. INDEMNITY

The Licensor shall indemnify the Licensee against all losses, damages, costs and expenses, without any monetary cap.

ARTICLE 3. TERMINATION

Either party may terminate this Agreement upon ninety (90) days' prior written notice.
"""

    print("Running quick backend test...")
    df, score, party_risk, summary = analyze_document(demo_text)
    print("Overall Score:", score)
    print("Party Risk:", party_risk)
    print(df[["index", "section", "risk_level", "reason"]])
    print("Summary:\n", summary[:500])

