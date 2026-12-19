# Standalone model inference, conversations and streaming (no agent here).
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage

from config import MODEL

load_dotenv()

# Create a model object directly
model = init_chat_model(MODEL)

# --- 1) Simple call with a string ---
response = model.invoke("Say hello in one short sentence.")
print("Simple:", response.content)

# --- 2) Conversation: send the full history as a list of messages ---
conversation = [
    SystemMessage("You are a friendly math tutor."),
    HumanMessage("What is 12 * 12?"),
    AIMessage("12 * 12 = 144."),
    HumanMessage("And if I divide that by 4?"),  # model needs the history to answer
]
response = model.invoke(conversation)
print("Conversation:", response.content)

# --- 3) Streaming: get the answer piece by piece ---
print("Streaming: ", end="")
for chunk in model.stream("Write a 2 line poem about Python."):
    print(chunk.text, end="", flush=True)
print()
