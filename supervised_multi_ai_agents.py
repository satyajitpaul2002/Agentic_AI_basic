# ================================
# SUPERVISED MULTI-AGENT SYSTEM
# ================================

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

import sympy
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

# ------------------------
# MEMORY
# ------------------------
memory = MemorySaver()

# ------------------------
# PYTHON MATH TOOL
# ------------------------
@tool
def python_math(expression: str) -> str:
    """Solve any mathematical expression using SymPy."""
    try:
        return str(sympy.sympify(expression).evalf())
    except:
        return "Invalid expression"


# ------------------------
# TOOLS SETUP
# ------------------------
search_tool = TavilySearch(max_results=3)
tools = [python_math, search_tool]

# ------------------------
# LLM SETUP
# ------------------------
supervisor_llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
worker_llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

worker_llm_with_tools = worker_llm.bind_tools(tools)


# ------------------------
# SUPERVISOR AGENT
# ------------------------
def supervisor(state: MessagesState):
    last_msg = state["messages"][-1].content

    response = supervisor_llm.invoke(
        f"""
        Decide which agent to call:

        - math_agent → math, calculation
        - research_agent → online research
        - writing_agent → writing tasks

        Return ONLY one of these:
        math_agent
        research_agent
        writing_agent

        User message: "{last_msg}"
        """
    )

    next_agent = response.content.strip()
    return {"next": next_agent}   # <-- MUST return dict


# ------------------------
# MATH AGENT
# ------------------------
def math_agent(state: MessagesState):
    print(">>> Math agent triggered")
    last_msg = state["messages"][-1].content
    response = worker_llm_with_tools.invoke(last_msg)

    # If LLM asked to call a tool → execute the tool
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            tool = {t.name: t for t in tools}[tool_name]
            tool_result = tool.invoke(tool_args)

            return {"messages": [tool_result]}

    # Else just return normal LLM content
    return {"messages": [response]}


# ------------------------
# RESEARCH AGENT
# ------------------------
def research_agent(state: MessagesState):
    last_msg = state["messages"][-1].content
    result = worker_llm_with_tools.invoke(last_msg)
    return {"messages": [result]}


# ------------------------
# WRITING AGENT
# ------------------------
def writing_agent(state: MessagesState):
    last_msg = state["messages"][-1].content
    response = worker_llm.invoke(f"Write a detailed explanation:\n{last_msg}")
    return {"messages": [response]}


# ------------------------
# BUILD GRAPH
# ------------------------
graph = StateGraph(MessagesState)

graph.add_node("supervisor", supervisor)
graph.add_node("math_agent", math_agent)
graph.add_node("research_agent", research_agent)
graph.add_node("writing_agent", writing_agent)

graph.add_edge(START, "supervisor")

graph.add_conditional_edges(
    "supervisor",
    lambda output: output["next"],  # <-- MUST extract the string
    {
        "math_agent": "math_agent",
        "research_agent": "research_agent",
        "writing_agent": "writing_agent",
    }
)


graph.add_edge("math_agent", END)
graph.add_edge("research_agent", END)
graph.add_edge("writing_agent", END)

agent_system = graph.compile(checkpointer=memory)


# ------------------------
# TEST EXECUTION
# ------------------------
if __name__ == "__main__":

    config = {"configurable": {"thread_id": "1"}}

    print("\n--- Math Query ---")
    result = agent_system.invoke({"messages": ["solve 23*88 + 12"]}, config=config)
    print(result["messages"][-1].content)

    print("\n--- Research Query ---")
    result = agent_system.invoke({"messages": ["what is the capital of Japan?"]}, config=config)
    print(result["messages"][-1].content)

    print("\n--- Writing Query ---")
    result = agent_system.invoke({"messages": ["write a short poem about stars"]}, config=config)
    print(result["messages"][-1].content)
