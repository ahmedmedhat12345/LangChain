# Advanced agent: context, memory and structured output.
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import BadRequestError
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver

from config import MODEL

load_dotenv()


# --- Context: read-only data we pass to the agent on each run ---
@dataclass
class Context:
    user_name: str
    user_city: str


# --- Tool that reads the context through "runtime" ---
@tool
def get_user_info(runtime: ToolRuntime[Context]) -> str:
    """Get the name and city of the current user."""
    ctx = runtime.context
    return f"Name: {ctx.user_name}, City: {ctx.user_city}"


# --- Structured output: the final answer must match this schema ---
class Answer(BaseModel):
    answer: str = Field(description="Short answer to the user")
    mood: str = Field(description="Mood of the answer: happy, neutral or sad")


# temperature=0 makes the model more stable
model = init_chat_model(MODEL, temperature=0)

# Agent with tools + memory. It answers in normal text.
agent = create_agent(
    model=model,
    tools=[get_user_info],
    system_prompt="You are a helpful assistant. Use tools when you need user info.",
    context_schema=Context,          # tells the agent what the context looks like
    checkpointer=InMemorySaver(),    # memory: saves the conversation per thread
)

# A second model that only turns text into our schema (no tools here).
# We split it in 2 steps because Groq models fail when tools and structured output are mixed.
structured_model = model.with_structured_output(Answer)

# thread_id = one conversation. Same id = same memory.
config = {"configurable": {"thread_id": "chat-1"}}
context = Context(user_name="Ahmed", user_city="Cairo")


# Helper: run the agent, then convert its answer to the Answer schema
def ask(text):
    for attempt in range(3):
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": text}]},
                config=config,
                context=context,
            )
            final_text = result["messages"][-1].content
            return structured_model.invoke(
                f"Fill the schema for this assistant answer:\n{final_text}"
            )
        except BadRequestError:
            print(f"Bad request from the model, retrying ({attempt + 1}/3)...")
    raise RuntimeError("Model failed 3 times. Try another MODEL in config.py")


# First message
r1 = ask("Hi! Who am I and where do I live?")
print("1:", r1)

# Second message: the agent remembers the first one because of the checkpointer
r2 = ask("What was my first question?")
print("2:", r2)

# Structured output is a real pydantic object, so we can use its fields
print("Mood:", r2.mood)