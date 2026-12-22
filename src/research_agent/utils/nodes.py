from dotenv import load_dotenv
from langchain.messages import SystemMessage, HumanMessage
from langgraph.types import interrupt
from langchain_core.messages import get_buffer_string

from .states import GeneralAnalystState, InterviewState, ResearchGraphState
from .models import llm
from .objects import Perspective, Analyst, SearchQuery
from .prompt import analyst_instructions, question_instructions, search_instructions, answer_instructions, section_writer_instructions, report_writer_instructions, intro_conclusion_instructions
from .tools import tavily_search

load_dotenv()

#creat analyst node
def create_analyst(state: GeneralAnalystState):
    """Create Analyst"""
    topic = state["topic"]
    max_analyst = state["max_analyst"]
    human_analyst_feedback = state.get("human_analyst_feedback") or ""

    #Enforce structured output
    structured_llm = llm.with_structured_output(Perspective)

    #System message
    system_message = analyst_instructions.format(topic=topic, max_analyst=max_analyst, human_analyst_feedback=human_analyst_feedback)

    #Create Analyst
    analysts = structured_llm.invoke([SystemMessage(content=system_message)] + [HumanMessage(content="Please Generate the set of Analyst.")])

    return {"analysts": analysts.analysts}

#human feedback node
def human_feedback(state: GeneralAnalystState):
    """Human feedabck for the analyst given"""
    feedback = interrupt({
        "question": "Are you okay with the analysts?",
        "analysts": [
            analyst.model_dump() if hasattr(analyst, "model_dump") else analyst for analyst in state.get("analysts", [])
        ],
        "instructions": "Return feedback to regenerate analysts or return continue/perfect/yes to approve and continue the graph"
    })

    if feedback is None:
        return {"human_analyst_feedback" : None}

    if isinstance(feedback, str):
        feedback = feedback.strip()

        if feedback == "":
            return {"human_analyst_feedback" : None}

        if feedback.lower() in {"continue", "perfect", "yes"}:
            return {"human_analyst_feedback" : None}

        return {"human_analyst_feedback" : feedback}

    return {"human_analyst_feedback" : None}

def interview_questions(state: InterviewState):
    """Node to generate interview"""

    #get the analyst
    analyst = state["analyst"]
    messages = state["messages"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    #generate questions
    system_message = question_instructions.format(goals=analyst.persona)
    question = llm.invoke([SystemMessage(content=system_message)]+messages)

    return {"messages": [question]}

def search_web(state: InterviewState):
    """Retrieve result from web"""
    
    #llm
    structured_llm = llm.with_structured_output(SearchQuery)

    #search_instructions
    system_message = SystemMessage(content=search_instructions)

    #search_query
    search_query = structured_llm.invoke([system_message]+state["messages"])

    #search
    data = tavily_search.invoke({"query": search_query.search_query})
    search_docs = data.get("results", data)

    #format
    formatted_search_docs = "\n\n----\n\n".join(
        [
            f'<Document href="{doc["url"]}">\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ]
    )

    return {"context": [formatted_search_docs]}

def search_web2(state: InterviewState):
    """Retrieve result from web"""
    
    #llm
    structured_llm = llm.with_structured_output(SearchQuery)

    #search_instructions
    system_message = SystemMessage(content=search_instructions)

    #search_query
    search_query = structured_llm.invoke([system_message]+state["messages"])

    #search
    data = tavily_search.invoke({"query": search_query.search_query})
    search_docs = data.get("results", data)

    #format
    formatted_search_docs = "\n\n----\n\n".join(
        [
            f'<Document href="{doc["url"]}">\n{doc["content"]}\n</Document>'
            for doc in search_docs
        ]
    )

    return {"context": [formatted_search_docs]}

def answer_question(state: InterviewState):
    """Answer interview questions"""

    analyst = state["analyst"]
    context= state["context"]
    messages = state["messages"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    #answer question
    system_message = answer_instructions.format(goals=analyst.persona, context=context)
    answer = llm.invoke([SystemMessage(content=system_message)]+messages)

    answer.name = 'expert'
    return {"messages": [answer]}

def save_interview(state: InterviewState):
    """Save interview"""

    messages = state["messages"]
    interview = get_buffer_string(messages)

    return {"interview": interview}

def write_section(state: InterviewState):
    """Node to write section"""
    analyst = state["analyst"]
    context= state["context"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    system_message = section_writer_instructions.format(focus=analyst.description)
    section = llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Use this source to write your section: {context}")])

    return {"sections": [section.content]}

def write_report(state: ResearchGraphState):
    """Write report"""

    topic = state["topic"]
    sections = state["sections"]

    formatted_sections = "\n\n".join(f"{section}" for section in sections)
    system_message = report_writer_instructions.format(topic=topic, context=formatted_sections)

    report = llm.invoke([SystemMessage(content=system_message)]+ [HumanMessage("Write a report based on these memos")])

    return {"content": report.content}

def write_introduction(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])
    
    # Summarize the sections into a final report
    
    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)    
    intro = llm.invoke([instructions]+[HumanMessage(content=f"Write the report introduction")]) 
    return {"introduction": intro.content}

def write_conclusion(state: ResearchGraphState):

    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])
    
    # Summarize the sections into a final report
    
    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)    
    conclusion = llm.invoke([instructions]+[HumanMessage(content=f"Write the report conclusion")]) 
    return {"conclusion": conclusion.content}

def finalize_report(state: ResearchGraphState):
    """ The is the "reduce" step where we gather all the sections, combine them, and reflect on them to write the intro/conclusion """
    # Save full final report
    content = state["content"]
    if content.startswith("## Insights"):
        content = content.strip("## Insights")
    if "## Sources" in content:
        try:
            content, sources = content.split("\n## Sources\n")
        except:
            sources = None
    else:
        sources = None

    final_report = state["introduction"] + "\n\n---\n\n" + content + "\n\n---\n\n" + state["conclusion"]
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources
    return {"final_report": final_report}