import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("❌ ERROR: GROQ_API_KEY not found. Check your .env file location and key value.")

# Initialize client
client = Groq(api_key=api_key)

# Test request
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "user", "content": "Give a short greeting message."}
    ],
    max_tokens=20,
)

print("Groq Response:", response.choices[0].message.content)
