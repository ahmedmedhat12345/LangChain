# Print all model names available for your Groq API key.
from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from the .env file
load_dotenv()

# Ask Groq for the list of active models
for m in sorted(Groq().models.list().data, key=lambda m: m.id):
    print(m.id)
