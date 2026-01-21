from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph,MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
# from langgraph.graph.message import add_message
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from typing import List
from dotenv import load_dotenv
import os

load_dotenv()

#  Langsmith Configuration

os.environ["LANGSMITH_TRACING"] = "true" 
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

memeory = MemorySaver()
# print("Loaded key:", os.getenv("OPENAI_API_KEY")) 



# class state(TypedDict):
#     messages: Annotated[List, add_message]
tool = TavilySearch(max_results=2)
tools = [tool]

llm= ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# def chatbot(state: MessagesState) -> str:
#     return {"messages": [llm.invoke(state["messages"][-1].content)]}

def llm_with_tool_fn(state: MessagesState) -> str:
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# graphbuilder = StateGraph(MessagesState)
# graphbuilder.add_node("llmchatbot", chatbot)
# graphbuilder.add_edge(START, "llmchatbot")
# graphbuilder.add_edge("llmchatbot", END)

graphbuilder = StateGraph(MessagesState)
graphbuilder.add_node("llmchatbot_with_tool", llm_with_tool_fn)
graphbuilder.add_node("tools", ToolNode(tools))
graphbuilder.add_edge(START, "llmchatbot_with_tool")
graphbuilder.add_conditional_edges( "llmchatbot_with_tool", tools_condition)
graphbuilder.add_edge("tools", 'llmchatbot_with_tool')
graph = graphbuilder.compile(checkpointer=memeory)

config = {"configurable": {"thread_id": "1"}}

# input = (graph.invoke({"messages": ["my name is satyajit"]}, config = config))
# print(input["messages"][-1].content)  # type: ignore

input = (graph.invoke({"messages": ["what is my name?"]}, config = config))
print(input["messages"][-1].content)  # type: ignore


