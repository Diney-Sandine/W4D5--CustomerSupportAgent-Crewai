import os
import sqlite3
from typing import Generator
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("CREWAI_STORAGE_DIR", r"C:\crewai_storage")
os.makedirs(os.environ["CREWAI_STORAGE_DIR"], exist_ok=True)

from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool

from tools.rag_tool import rag_search_tool
from tools.sheets_tool import log_to_google_sheet

ANTI_HALLUCINATION_RULE = (
    "STRICT ANTI-HALLUCINATION RULE: Never invent, guess, or fabricate facts, policies, "
    "numbers, URLs, or details. Base factual answers strictly on retrieved tool outputs or "
    "search results. If factual information is missing or uncertain, state that it could not "
    "be verified from available sources."
)


def _build_crew(customer_query: str, stream: bool = False, memory: bool = True) -> Crew:
    """Builds the sequential 3-agent crew with verbose=True."""
    llm = LLM(
        model="openai/gpt-4o-mini",
        temperature=0.2,
        stream=stream,
    )
    web_search_tool = SerperDevTool()

    rag_agent = Agent(
        role="Internal Knowledge Base Support Specialist",
        goal="Answer using ONLY facts from the Knowledge Base RAG Tool, or mark greetings.",
        backstory=(
            "Concise support specialist checking internal docs first. "
            "If the message is purely a greeting or introduction, output 'GREETING_DETECTED'. "
            + ANTI_HALLUCINATION_RULE
        ),
        tools=[rag_search_tool],
        llm=llm,
        verbose=True,
        max_iter=2,
        allow_delegation=False,
    )

    web_agent = Agent(
        role="Web Research Support Specialist",
        goal="Answer using SerperDevTool search results only, or mark greetings.",
        backstory=(
            "Concise web researcher using SerperDevTool. "
            "If the message is purely a greeting or introduction, output 'GREETING_DETECTED'. "
            + ANTI_HALLUCINATION_RULE
        ),
        tools=[web_search_tool],
        llm=llm,
        verbose=True,
        max_iter=2,
        allow_delegation=False,
    )

    decision_agent = Agent(
        role="Support Quality Evaluator & Response Coordinator",
        goal=(
            "Greet politely if the message is a greeting/introduction, or pick the single best "
            "verified answer from Agent 1 and Agent 2, log to Google Sheets, and output ONLY "
            "that single final response."
        ),
        backstory=(
            "Concise senior support lead. For greetings/introductions (e.g., 'Hi, I'm Danny'), "
            "reply warmly (e.g., 'Hello Danny, how may I assist you today?'). For support queries, "
            "choose the single best grounded answer (preferring valid internal KB answers, or "
            "verified web answers when internal docs lack info). Output ONLY one final response. "
            + ANTI_HALLUCINATION_RULE
        ),
        tools=[log_to_google_sheet],
        llm=llm,
        verbose=True,
        max_iter=2,
        allow_delegation=False,
    )

    rag_task = Task(
        description=(
            f"Customer Message: {customer_query}\n\n"
            "If purely a greeting or introduction, return 'GREETING_DETECTED'. "
            "Otherwise, use the Knowledge Base RAG Tool and answer strictly from retrieved docs."
        ),
        expected_output="'GREETING_DETECTED' or a factual answer grounded in internal docs.",
        agent=rag_agent,
    )

    web_task = Task(
        description=(
            f"Customer Message: {customer_query}\n\n"
            "If purely a greeting or introduction, return 'GREETING_DETECTED'. "
            "Otherwise, use SerperDevTool and answer strictly from web search results."
        ),
        expected_output="'GREETING_DETECTED' or a factual answer grounded in web search results.",
        agent=web_agent,
    )

    decide_and_log_task = Task(
        description=(
            f"Customer Message: {customer_query}\n\n"
            "1. If the message is a greeting or introduction (e.g., 'Hi', 'Hi, I'm Danny'), create a "
            "friendly greeting using the user's name if provided (e.g., 'Hello Danny, how may I assist you today?').\n"
            "2. Otherwise, compare Agent 1's answer (`rag_answer`) and Agent 2's answer (`web_answer`) "
            "and pick the SINGLE best, accurate, non-hallucinated response.\n"
            "3. Call 'Google Sheets Support Logger' with customer_query, rag_answer, web_answer, "
            "and final_best_response.\n"
            "4. Return ONLY the single final customer-facing response (no labels, no 'Response 1/2', "
            "no logging notes)."
        ),
        expected_output="A single final customer-facing response with no extra labels or notes.",
        agent=decision_agent,
        context=[rag_task, web_task],
    )

    return Crew(
        agents=[rag_agent, web_agent, decision_agent],
        tasks=[rag_task, web_task, decide_and_log_task],
        process=Process.sequential,
        verbose=True,
        memory=memory,
    )


def _kickoff_safely(customer_query: str, stream: bool) -> str:
    """Runs the crew with memory=True, falling back to memory=False on SQLite disk I/O errors."""
    inputs = {"customer_query": customer_query}
    try:
        crew = _build_crew(customer_query=customer_query, stream=stream, memory=True)
        return str(crew.kickoff(inputs=inputs)).strip()
    except Exception as exc:
        err_msg = str(exc).lower()
        if isinstance(exc, sqlite3.OperationalError) or "disk i/o" in err_msg or "database" in err_msg:
            fallback_crew = _build_crew(customer_query=customer_query, stream=stream, memory=False)
            return str(fallback_crew.kickoff(inputs=inputs)).strip()
        raise


def run_customer_support_crew(customer_query: str) -> str:
    """Runs the 3 agents sequentially and returns the single best final response."""
    return _kickoff_safely(customer_query=customer_query, stream=False)


def stream_customer_support_crew(customer_query: str) -> Generator[str, None, None]:
    """Yields chunks for Streamlit streaming while running the sequential crew."""
    final_text = _kickoff_safely(customer_query=customer_query, stream=True)

    for word in final_text.split(" "):
        yield word + " "
        