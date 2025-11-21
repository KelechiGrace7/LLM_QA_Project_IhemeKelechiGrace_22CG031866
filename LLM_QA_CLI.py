import os
import re
import sys

try:
    from google import genai
except ImportError:
    genai = None

MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Initialize Gemini client
if genai:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
else:
    client = None


def preprocess(text: str) -> dict:
    orig = text.strip()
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


def ask_llm(prompt: str) -> str:
    if client is None:
        return "Error: google-genai package not installed."

    try:
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return resp.text
    except Exception as e:
        return f"Error calling Gemini API: {str(e)}"


def cli():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        processed = preprocess(question)
        prompt = build_prompt(processed)
        answer = ask_llm(prompt)
        print("Question:", question)
        print("Answer:", answer)
        return

    print("LLM Q&A CLI — Type 'exit' to quit.")
    while True:
        question = input("Ask: ").strip()
        if question.lower() in ["exit", "quit"]:
            break
        processed = preprocess(question)
        prompt = build_prompt(processed)
        answer = ask_llm(prompt)
        print("→", answer)


if __name__ == "__main__":
    cli()
