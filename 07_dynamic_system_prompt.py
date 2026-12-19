# Dynamic system prompt: the prompt changes based on the context.
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest

from config import MODEL

load_dotenv()


@dataclass
class Context:
    user_role: str  # "beginner" or "expert"


# This function runs before every model call and returns the system prompt
@dynamic_prompt
def role_based_prompt(request: ModelRequest) -> str:
    role = request.runtime.context.user_role
    base = "You are a helpful programming assistant."
    if role == "beginner":
        return base + " Explain in very simple words, with an easy example."
    return base + " Be short and technical. No basic explanations."


agent = create_agent(
    model=MODEL,
    middleware=[role_based_prompt],
    context_schema=Context,
)

question = {"messages": [{"role": "user", "content": "What is a decorator in Python?"}]}

# Same question, different context = different answer style
for role in ["beginner", "expert"]:
    result = agent.invoke(question, context=Context(user_role=role))
    print(f"--- {role} ---\n{result['messages'][-1].content}\n")
