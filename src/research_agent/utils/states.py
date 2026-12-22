from typing import TypedDict, NotRequired, Optional, List, Annotated
from .objects import Analyst
from langgraph.graph import MessagesState
import operator

#General State
class GeneralAnalystState(TypedDict):
    topic: str #Research Topic
    max_analyst: int #Max Analyst
    human_analyst_feedback: NotRequired[Optional[str]] #Human Feedback
    analysts: NotRequired[List[Analyst]] #List of Analysts

class InterviewState(MessagesState):
    max_num_turns: int #Max number of turns
    context: Annotated[list, operator.add] #source of docs
    analyst: Analyst #Analyst
    interview: str #interview questions
    sections: list #final key to send API in outer state

class ResearchGraphState(TypedDict):
    topic: str #Research Topic
    max_analyst: int #Max Analyst
    human_analyst_feedback: NotRequired[Optional[str]] #Human Feedback
    analysts: NotRequired[List[Analyst]] #List of Analysts
    sections: Annotated[list, operator.add] # Send() API key
    introduction: str
    content: str
    conclusion: str
    final_report: str