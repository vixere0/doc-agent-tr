from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


class AgentState(TypedDict):
    query: str
    context: str
    response: str
    mode: str


def get_llm(api_key):
    return ChatGroq(model="llama-3.1-8b-instant", api_key=api_key, temperature=0.3)


def retrieve_node(state, vectorstore):
    from core.vectorstore import retrieve_context
    return {**state, "context": retrieve_context(vectorstore, state["query"], k=4)}


def generate_node(state, llm):
    system = SystemMessage(content=(
        "You are an intelligent document analysis assistant. "
        "Answer questions using only the provided context. "
        "If the answer is not in the context, say so clearly. "
        "Reply in the same language as the question."
    ))
    human = HumanMessage(content=f"Context:\n{state['context']}\n\nQuestion: {state['query']}")
    return {**state, "response": llm.invoke([system, human]).content}


def summarize_node(state, llm):
    system = SystemMessage(content=(
        "You are a document summarization assistant. "
        "Summarize the document under these headings: "
        "1. Main Topic, 2. Key Points, 3. Important Details, 4. Conclusion. "
        "Match the language of the document."
    ))
    human = HumanMessage(content=f"Document:\n{state['context']}")
    return {**state, "response": llm.invoke([system, human]).content}


def keypoints_node(state, llm):
    system = SystemMessage(content=(
        "You are a document analysis expert. "
        "Extract and list: critical dates, numerical data, key names/organizations, action items. "
        "Match the language of the document."
    ))
    human = HumanMessage(content=f"Document:\n{state['context']}")
    return {**state, "response": llm.invoke([system, human]).content}


def route(state):
    return state.get("mode", "qa")


def build_agent(vectorstore, api_key):
    llm = get_llm(api_key)

    graph = StateGraph(AgentState)
    graph.add_node("retrieve",  lambda s: retrieve_node(s, vectorstore))
    graph.add_node("generate",  lambda s: generate_node(s, llm))
    graph.add_node("summarize", lambda s: summarize_node(s, llm))
    graph.add_node("keypoints", lambda s: keypoints_node(s, llm))

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges("retrieve", route, {
        "qa":        "generate",
        "summarize": "summarize",
        "keypoints": "keypoints",
    })
    graph.add_edge("generate",  END)
    graph.add_edge("summarize", END)
    graph.add_edge("keypoints", END)

    return graph.compile()
