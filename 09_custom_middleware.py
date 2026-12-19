# Custom middleware: run our own code before and after the model.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langgraph.runtime import Runtime

from config import MODEL

load_dotenv()


# A middleware is a class with hooks. Each hook runs at a specific moment.
class LoggingMiddleware(AgentMiddleware):
    # Runs right before each model call
    def before_model(self, state: AgentState, runtime: Runtime):
        print(f"[before_model] messages so far: {len(state['messages'])}")
        return None  # None = do not change the state

    # Runs right after each model call
    def after_model(self, state: AgentState, runtime: Runtime):
        print(f"[after_model] model said: {state['messages'][-1].content[:60]!r}")
        return None


agent = create_agent(
    model=MODEL,
    middleware=[LoggingMiddleware()],
)

result = agent.invoke({"messages": [{"role": "user", "content": "Tell me a fun fact."}]})
print("Final:", result["messages"][-1].content)
