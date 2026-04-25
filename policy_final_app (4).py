import os
import re
import fitz
import PyPDF2
import nltk
from nltk.tokenize import sent_tokenize
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai


# NLTK Setup

for pkg in ['punkt', 'punkt_tab']:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)


# API Setup

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = None

if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print(" Gemini Connected")
    except:
        print(" Gemini connection failed.")
else:
    print(" No GEMINI_API_KEY found in .env file.")


# STEP 1 — PDF Extraction & Preprocessing

def extract_text_from_pdf(file_path):
    try:
        doc  = fitz.open(file_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        if text.strip():
            return text.strip()
    except Exception:
        pass
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages  = [p.extract_text() for p in reader.pages if p.extract_text()]
        return "\n".join(pages).strip()
    except Exception:
        return ""

def clean_text(text):
    text = re.sub(r'Page No\.\s*', '', text)
    text = re.sub(r'Page \d+ of \d+', '', text)
    text = re.sub(r'^\s*[ivxlcdm]+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = text.lower()
    return text.strip()

# STEP 2 — Summarization

def summarize_gemini(cleaned_text):
    prompt = (
        "You are a senior policy analyst. Read the following policy document text "
        "and generate a structured summary.\n\n"

        "First, begin with a 1-2 sentence INTRODUCTION paragraph that states what the policy is, "
        "who issued it, and what problem it addresses.\n\n"

        "After the introduction, generate the summary using EXACTLY the three numbered section headings below.\n"
        "Use numbering exactly as shown (1., 2., 3.).\n"
        "Do NOT use bold formatting, asterisks (**), or markdown symbols.\n"
        "Do NOT modify or rephrase the headings.\n"
        "Each section must be written as a paragraph under its heading.\n\n"

        "1. Main Goals of the Policy\n"
        "2. Key Measures and Strategies\n"
        "3. Overall Direction of the Policy\n\n"

        "Write in formal policy style. No bullet points.\n\n"

        f"Policy Document Text:\n{cleaned_text[:12000]}"
    )

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash", contents=prompt
    )
    return response.text.strip()


# In-memory policy store

POLICY_STORE = {
    "raw":      "",
    "cleaned":  "",
    "summary":  "",
    "filename": "",
}


# STEP 3 & 4 — Questions

STEP1 = "What is the name of your policy adaptation scenario?"
STEP2 = "Who is the primary target audience in this scenario?"
STEP3 = "What are the key constraints or challenges in this scenario?"

def get_policy_text():
    summary  = POLICY_STORE["summary"]
    cleaned  = POLICY_STORE["cleaned"]
    if not summary and not cleaned:
        return ""
    return (
        "=== POLICY SUMMARY ===\n\n"
        f"{summary}\n\n"
        "=== DETAILED POLICY STATEMENTS ===\n\n"
        f"{cleaned[:6000]}"
    )

def build_paragraph_prompt(scenario_name, audience, constraints):
    return f"""
You are a senior national policy analyst.

Below is the policy document that was uploaded and summarised:

{get_policy_text()}

=== YOUR TASK ===

Based on the policy above, write a detailed academic scenario paragraph (minimum 150 words)
explaining how this policy would need to be adapted for the following context.

Scenario Name: {scenario_name}
Target Audience: {audience}
Constraints or Challenges: {constraints}

Your paragraph MUST:
- Reference at least 2 specific sections or objectives from the policy
- Explain clearly WHY the policy needs adaptation for this specific context
- Describe HOW the priorities or focus areas shift given the audience and constraints
- Mention what new measures or approaches would be needed
- Be written in formal academic tone
- Be in paragraph format only — no bullet points, no headings
- Do NOT use markdown symbols like **, ##, or *
"""

def build_draft_prompt(scenario_name, audience, constraints):
    # ── STEP 4: Use ONLY the summarised policy as input ──
    # Assignment requires: "Using the summarised policy as input,
    # generate adapted policy drafts"
    # Step 3 uses both summary + raw text for richer section references.
    # Step 4 uses summary ONLY to prove the summarisation step is meaningful.
    summary_only = POLICY_STORE["summary"]

    return f"""
You are a senior government policy drafter.

Below is the SUMMARISED policy document.
This summary is your ONLY input — use ONLY content from it.
Do not invent facts or add information not present in this summary.

=== SUMMARISED POLICY ===

{summary_only}

=== YOUR TASK ===

Generate a full adapted policy draft for the following scenario.
Use ONLY content from the summary above — do not invent facts.

Scenario Name: {scenario_name}
Target Audience: {audience}
Constraints or Challenges: {constraints}

OUTPUT STRUCTURE — use exactly these 6 sections:

1. PREAMBLE
Explain why this policy needs adaptation for this scenario.
Reference the policy's core intent and specific sections.

2. STRATEGIC OBJECTIVES
List 4-5 objectives that refocus the policy for this scenario.
Each must reference the source policy.

3. KEY PRIORITY INITIATIVES
Describe 4-5 concrete programmes adapted for this scenario.
Name a lead agency for each initiative.

4. GOVERNANCE & ACCOUNTABILITY
Describe oversight arrangements, reporting requirements,
and compliance mechanisms for this scenario.

5. IMPLEMENTATION TIMELINE
Phase 1 — Year 1: Immediate foundation actions
Phase 2 — Years 2-3: Medium-term rollout
Phase 3 — Year 4+: Long-term institutionalisation

6. STRATEGIC ALIGNMENT
Explain how this adapted draft connects back to the
original policy's broader vision and goals.

RULES:
- Use formal official government policy language
- Every section must clearly reflect the scenario
- Derive all content from the source policy above
- Do NOT use any markdown symbols like **, ##, ###, or *
- Use plain text only — no bold, no heading markers
"""

def clean_markdown(text):
    """Remove markdown symbols: ## headings, **bold**, * bullets"""
    import re
    # Remove ## ### heading markers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Remove **bold** markers
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    # Remove standalone * bullet prefix
    text = re.sub(r'^\s*\*\s+', '  ', text, flags=re.MULTILINE)
    # Clean trailing spaces
    text = re.sub(r'[ \t]+$', '', text, flags=re.MULTILINE)
    return text.strip()

def generate_gemini(prompt):
    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash", contents=prompt
    )
    return clean_markdown(response.text.strip())

def chat_with_user(message, history):
    if not POLICY_STORE["summary"]:
        return " Please upload and summarise a policy document first using the left panel."

    user_turns = [m["content"] for m in history if m["role"] == "user"]
    count = len(user_turns)

    if count == 0:
        return STEP1
    elif count == 1:
        return STEP2
    elif count == 2:
        return STEP3
    else:
        scenario_name = user_turns[1]
        audience      = user_turns[2]
        constraints   = message
        try:
            paragraph = generate_gemini(build_paragraph_prompt(scenario_name, audience, constraints))
            return (
                f"✅ Scenario Summary\n\n"
                f"◆ Scenario: {scenario_name}\n"
                f"◆ Audience: {audience}\n"
                f"◆ Constraints: {constraints}\n\n"
                f"─────────────────────────────\n\n"
                f"📄 Generated Scenario Paragraph:\n\n"
                f"{paragraph}\n\n"
                f"─────────────────────────────\n\n"
                f" Would you like a full policy draft for this scenario?\n"
                f"Click 'Generate Full Policy Draft' below or define another scenario."
            )
        except Exception as e:
            return f" Gemini error: {e}"

def generate_full_draft(scenario_name, audience, constraints):
    try:
        draft = generate_gemini(build_draft_prompt(scenario_name, audience, constraints))
        return (
            f"📄 ADAPTED POLICY DRAFT \n"
            f"{'═' * 45}\n\n"
            f"SCENARIO : {scenario_name.upper()}\n"
            f"AUDIENCE : {audience}\n"
            f"{'═' * 45}\n\n"
            f"{draft}\n\n"
            f"{'═' * 45}\n\n"
            f"🔄 Want to define another scenario? Click ↺ to reset."
        )
    except Exception as e:
        return f" Gemini error: {e}"

# Flask App

app = Flask(__name__)
CORS(app)

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"status": "error", "message": "Only PDF files supported"}), 400
    temp_path = os.path.join(os.path.dirname(__file__), "temp_policy.pdf")
    file.save(temp_path)
    raw     = extract_text_from_pdf(temp_path)
    cleaned = clean_text(raw)
    if not cleaned.strip():
        return jsonify({"status": "error", "message": "Could not extract text from PDF"}), 400
    POLICY_STORE["raw"]      = raw
    POLICY_STORE["cleaned"]  = cleaned
    POLICY_STORE["filename"] = file.filename
    POLICY_STORE["summary"]  = ""
    sentences = sent_tokenize(cleaned)
    return jsonify({
        "status":    "ok",
        "filename":  file.filename,
        "chars":     len(cleaned),
        "sentences": len(sentences),
        "preview":   cleaned[:500]
    })

@app.route("/summarize", methods=["POST"])
def summarize():
    if not POLICY_STORE["cleaned"]:
        return jsonify({"status": "error", "message": "No policy uploaded yet"}), 400
    try:
        summary = summarize_gemini(POLICY_STORE["cleaned"])
        POLICY_STORE["summary"] = summary
        return jsonify({"status": "ok", "summary": summary})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    data    = request.get_json()
    message = data.get("message", "")
    history = data.get("history", [])
    reply   = chat_with_user(message, history)
    return jsonify({"reply": reply})

@app.route("/generate_draft", methods=["POST"])
def generate_draft():
    data          = request.get_json()
    scenario_name = data.get("scenario_name", "")
    audience      = data.get("audience", "")
    constraints   = data.get("constraints", "")
    reply         = generate_full_draft(scenario_name, audience, constraints)
    return jsonify({"reply": reply})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":   "ok",
        "policy":   POLICY_STORE["filename"] or "none",
        "summarized": bool(POLICY_STORE["summary"])
    })

if __name__ == "__main__":
    print(" Policy Web App running at http://127.0.0.1:7860")
    print(" Open policy_app.html in your browser")
    app.run(host="127.0.0.1", port=7860, debug=False)