from langgraph.graph import END
from typing import Literal
from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Send

from dotenv import load_dotenv
from .states import GeneralAnalystState, InterviewState, ResearchGraphState

load_dotenv()

#condiitional edges
def should_continue(state: GeneralAnalystState) -> Literal["create_analyst",  END]:
    """Conditionl state for human feedback"""

    human_feedback = state.get("human_analyst_feedback", None)

    if human_feedback:
        return "create_analyst"

    return END

def route_messages(state: InterviewState, name: str='expert'):
    """Route between Question and Answer"""

    #get messages
    messages = state["messages"]
    max_num_turns = state.get("max_num_turns", 2)

    #Check length of messages
    num_responses = len([m for m in messages if isinstance(m, AIMessage) and m.name == name])

    if num_responses >= max_num_turns:
        return 'save_interview'
    return "ask_question"

def initiate_all_interviews(state: ResearchGraphState):
    """send each interview in the sub graph with Send"""

    human_analyst_feedback = state.get("human_analyst_feedback")

    if human_analyst_feedback:
        return "create_analysts"
    else:
        topic = state['topic']
        return [
            Send("conduct_interview", {
                "analyst": analyst,
                "messages": [HumanMessage(content=f"so you said you are writing an article on {topic}")]
            }) for analyst in state['analysts']
        ]