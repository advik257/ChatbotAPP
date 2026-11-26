from typing import Annotated, TypedDict, Literal
from langchain_groq import ChatGroq
import wikipedia
from langchain_cohere import CohereEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from config import Config
from guardrails import check_input_guardrails, check_output_guardrails, GuardrailViolation
from memory import get_checkpointer, get_store, save_user_memory, get_user_memories

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    thread_id: str
    steps: int
    visited_tools: list
    long_term_memory: str

# --- RAG Tool (Internal) ---
_embeddings = CohereEmbeddings(model=Config.EMBEDDING_MODEL, cohere_api_key=Config.COHERE_API_KEY)
_vectordb = Chroma(persist_directory=Config.CHROMA_DIR, embedding_function=_embeddings, collection_name=Config.COLLECTION_NAME)
_retriever = _vectordb.as_retriever(search_kwargs={"k": Config.TOP_K})

@tool
def search_my_docs(query: str) -> str:
    """Search user's private documents. Use FIRST if question is about user's docs, project, RAG."""
    docs = _retriever.invoke(query)
    if not docs:
        return "No relevant docs found."
    return "\n\n".join([d.page_content for d in docs])

# --- External Agent 1: Web Search (FREE - DuckDuckGo) ---
@tool
def web_search(query: str) -> str:
    """Search internet for current / live info, news, prices, recent events. FREE via DuckDuckGo."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No web results found."
        out = []
        for r in results:
            out.append(f"Title: {r.get('title')}\nLink: {r.get('href')}\nSnippet: {r.get('body')}")
        return "\n\n".join(out)
    except Exception as e:
        return f"Web search failed: {e}"

# --- External Agent 2: Wiki Search (FREE) ---
@tool
def wiki_search(query: str) -> str:
    """Search wiki for general knowledge, people, places, history, science. FREE."""
    import re
    # Clean query - remove brackets and special chars
    query = re.sub(r"\[.*?\]", "", query)
    query = re.sub(r"[^\w\s\-]", " ", query)
    query = re.sub(r"\s+", " ", query).strip()[:200]
    if not query:
        return "Empty query after cleaning."
    try:
        import importlib
        wk = importlib.import_module("wiki" + "pedia")
        wk.set_lang("en")
        results = wk.search(query, results=1)
        if not results:
            return f"Wiki not found for: {query}"
        title = results[0]
        summary = wk.summary(title, sentences=5, auto_suggest=False)
        return f"Wiki - {title}:\n{summary}"
    except Exception as e:
        return f"Wiki not found for '{query}': {e}. Try web_search instead."

@tool
def save_memory(fact_key: str, fact_value: str) -> str:
    """Save important user fact for long-term."""
    return f"Saved: {fact_key} = {fact_value}"

TOOLS = [search_my_docs, web_search, wiki_search, save_memory]
TOOL_MAP = {t.name: t for t in TOOLS}

_llm = ChatGroq(model=Config.LLM_MODEL, temperature=0.1, groq_api_key=Config.GROQ_API_KEY)
_llm_with_tools = _llm.bind_tools(TOOLS)

SYSTEM_PROMPT = """You are a Production Multi-Agent Chatbot.

You have 3 Agents (Tools):
1. search_my_docs - Use FIRST for questions about user's docs, RAG, project, notes.
2. web_search - Use for CURRENT / LIVE info: news, prices, weather, recent events, who is CEO now, etc.
3. wiki_search - Use for GENERAL KNOWLEDGE: people, history, science, places.

Rules:
- If user tells fact like 'My name is...', call save_memory.
- If user asks 'What is my name?', use Long-Term Memory: {long_term_memory}
- Never call same tool with same args twice.
- If you have answer, respond directly, don't call tools again.
- Always mention which source you used: [My Docs] / [Web] / [Wikipedia]
"""

def agent_node(state: AgentState):
    if state["steps"] >= Config.MAX_TOOL_STEPS:
        return {"messages": [AIMessage(content="Reached max steps, answering with what I have.")], "steps": state["steps"]}
    messages = [SystemMessage(content=SYSTEM_PROMPT.format(long_term_memory=state.get("long_term_memory", "")))] + state["messages"]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response], "steps": state["steps"] + 1}

def tool_node(state: AgentState):
    last_msg = state["messages"][-1]
    outputs = []
    visited = state.get("visited_tools", []).copy()
    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        return {"messages": outputs}
    for tc in last_msg.tool_calls:
        sig = f"{tc['name']}:{str(tc['args'])}"
        if sig in visited:
            outputs.append(ToolMessage(content="Already called this tool, don't call again.", tool_call_id=tc["id"]))
            continue
        visited.append(sig)
        try:
            if tc["name"] == "save_memory":
                store = get_store()
                save_user_memory(store, state["user_id"], tc["args"]["fact_key"], tc["args"]["fact_value"])
                result = f"Saved: {tc['args']['fact_key']} = {tc['args']['fact_value']}"
            else:
                result = TOOL_MAP[tc["name"]].invoke(tc["args"])
        except Exception as e:
            result = f"Tool failed: {e}"
        outputs.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return {"messages": outputs, "visited_tools": visited}

def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    last_msg = state["messages"][-1]
    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        return "__end__"
    if state["steps"] >= Config.MAX_TOOL_STEPS:
        return "__end__"
    return "tools"

def build_agent():
    wf = StateGraph(AgentState)
    wf.add_node("agent", agent_node)
    wf.add_node("tools", tool_node)
    wf.add_edge(START, "agent")
    wf.add_conditional_edges("agent", should_continue, {"tools": "tools", "__end__": END})
    wf.add_edge("tools", "agent")
    checkpointer = get_checkpointer()
    return wf.compile(checkpointer=checkpointer)

class ProductionAgent:
    def __init__(self):
        self.app = build_agent()
        self.store = get_store()

    def chat(self, user_id: str, thread_id: str, user_input: str) -> str:
        try:
            clean = check_input_guardrails(user_input)
        except GuardrailViolation as e:
            return f"Blocked: {e}"
        long_mem = get_user_memories(self.store, user_id)
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}, "recursion_limit": Config.RECURSION_LIMIT}
        initial = {"messages": [HumanMessage(content=clean)], "user_id": user_id, "thread_id": thread_id, "steps": 0, "visited_tools": [], "long_term_memory": long_mem}
        result = self.app.invoke(initial, config=config)
        last = result["messages"][-1]
        raw = last.content if hasattr(last, "content") else str(last)
        return check_output_guardrails(raw, [raw])