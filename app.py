import os
import re
from flask import Flask, render_template, request, redirect, url_for, flash

# Load .env if exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except:
    pass

# Google Gemini / GenAI SDK
try:
    from google import genai
except ImportError:
    genai = None

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "change-me")

MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Initialize Gemini client
if genai:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
else:
    client = None


def preprocess(text: str) -> dict:
    """Basic preprocessing: lowercase, remove punctuation, tokenize."""
    orig = (text or "").strip()
    lowered = orig.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", "", lowered)
    tokens = cleaned.split()
    return {
        "original": orig,
        "cleaned": cleaned,
        "tokens": tokens,
        "tokens_joined": " ".join(tokens),
    }


def build_prompt(processed: dict) -> str:
    return (
        "You are a helpful assistant. Answer clearly and directly.\n\n"
        f"Original question:\n{processed['original']}\n\n"
        f"Processed tokens:\n{processed['tokens_joined']}"
    )


def call_llm(prompt: str) -> str:
    if client is None:
        return "Error: google-genai package is not installed."

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Error calling Gemini API: {str(e)}"


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        question = request.form.get("question", "")
        if not question.strip():
            flash("Please enter a question.")
            return redirect(url_for("index"))

        processed = preprocess(question)
        prompt = build_prompt(processed)
        answer = call_llm(prompt)

        return render_template(
            "index.html",
            question=question,
            processed=processed,
            prompt=prompt,
            answer=answer,
        )

    return render_template("index.html")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

