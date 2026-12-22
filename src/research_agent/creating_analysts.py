from langgraph.graph import START, END, StateGraph
from dotenv import load_dotenv

from .utils.nodes import create_analyst, human_feedback
from .utils.states import GeneralAnalystState
from .utils.edges import should_continue

load_dotenv()

#Create Graph
#State 
#Node create_analyst
#Edge Simple edge

builder = StateGraph(GeneralAnalystState)
builder.add_node("create_analyst", create_analyst)
builder.add_node("human_feedback", human_feedback)

builder.add_edge(START, "create_analyst")
builder.add_edge("create_analyst", "human_feedback")
builder.add_conditional_edges("human_feedback", should_continue)

graph = builder.compile()