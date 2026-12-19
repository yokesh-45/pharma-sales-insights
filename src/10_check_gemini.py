import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY not found. Check the .env file in the project root.")

client = genai.Client(api_key=key)

print("Flash models visible to your key:")
for m in client.models.list():
    if "flash" in m.name.lower():
        actions = getattr(m, "supported_actions", None)
        print(" ", m.name.replace("models/", ""), "|", actions)

model = os.getenv("GEMINI_MODEL")
if not model:
    print("\nSet GEMINI_MODEL in .env to one of the names above, then run again.")
else:
    resp = client.models.generate_content(
        model=model, contents="Reply with exactly: Gemini connection works.")
    print("\nTest call with", model, "->", resp.text)