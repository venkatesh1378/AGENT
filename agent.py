import streamlit as st
import tempfile
import random
from typing import TypedDict, Literal, List
from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.2,
    google_api_key="AIzaSyB3EcSoQEieaENiMRHhxYz0xpSo9N_ep98"
)

class ResearchAgent(TypedDict):
    question: str
    pdf: bytes
    entire_information: str
    output: str
    chosen_tool: str
    tool_history: List[str]
    mistakes: List[str]
    learned_rules: List[str]
    reflection: str
    eligibility: Literal["PASS", "FAIL"]
    iteration: int




def input_question(state: ResearchAgent) -> ResearchAgent:
    return state

def extract_pdf(state: ResearchAgent) -> ResearchAgent:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(state["pdf"])
        path = tmp.name
    docs = PyPDFLoader(path).load()
    state["entire_information"] = "\n".join(d.page_content for d in docs)
    return state


def overview_tool(state):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Give a clear overview of the paper."),
        ("human", "{paper}")
    ])
    state["output"] = llm.invoke(
        prompt.format_messages(paper=state["entire_information"])
    ).content
    return state

def summarization_tool(state):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize the paper clearly."),
        ("human", "{paper}")
    ])
    state["output"] = llm.invoke(
        prompt.format_messages(paper=state["entire_information"])
    ).content
    return state

def diagram_tool(state):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Explain architecture/pipeline step-by-step. "
         "Use bullet points. Correct spelling mistakes."),
        ("human", "{paper}")
    ])
    state["output"] = llm.invoke(
        prompt.format_messages(paper=state["entire_information"])
    ).content
    return state

def maths_tool(state):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Explain mathematical aspects clearly."),
        ("human", "{paper}")
    ])
    state["output"] = llm.invoke(
        prompt.format_messages(paper=state["entire_information"])
    ).content
    return state

def comparison_tool(state):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Compare methods and list limitations."),
        ("human", "{paper}")
    ])
    state["output"] = llm.invoke(
        prompt.format_messages(paper=state["entire_information"])
    ).content
    return state

TOOLS = {
    "overview_tool": overview_tool,
    "summarization_tool": summarization_tool,
    "diagram_tool": diagram_tool,
    "maths_tool": maths_tool,
    "comparison_tool": comparison_tool
}


def keyword_intent(question: str):
    q = question.lower()
    if any(k in q for k in ["architecture", "pipeline", "flow", "internal", "design"]):
        return "diagram_tool"
    if any(k in q for k in ["math", "formula", "loss", "equation"]):
        return "maths_tool"
    if any(k in q for k in ["compare", "difference", "benchmark", "vs"]):
        return "comparison_tool"
    if any(k in q for k in ["summary", "summarize", "brief"]):
        return "summarization_tool"
    return None

def semantic_intent(question: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You classify question intent into ONE tool."),
        ("human", f"""
Question:
{question}

Tools:
- overview_tool
- summarization_tool
- diagram_tool
- maths_tool
- comparison_tool

Return ONLY tool name.
""")
    ])
    return llm.invoke(prompt.format_messages()).content.strip()

def detect_intent(question: str) -> str:
    intent = keyword_intent(question)
    if intent:
        return intent
    return semantic_intent(question)
def planner(state: ResearchAgent) -> ResearchAgent:
    expected = detect_intent(state["question"])

    
    if state["iteration"] == 0:
        tool = random.choice(list(TOOLS.keys()))
    else:
        
        tool = expected
        for rule in state["learned_rules"]:
            if "always use" in rule:
                tool = rule.split("always use")[-1].strip()

    state["chosen_tool"] = tool
    state["tool_history"].append(tool)

    return TOOLS[tool](state)
def evaluation_node(state: ResearchAgent) -> ResearchAgent:
    mistakes = []
    expected = detect_intent(state["question"])

    if state["chosen_tool"] != expected:
        mistakes.append(
            f"Tool misuse: expected {expected}, used {state['chosen_tool']}"
        )

    if not state["output"] or len(state["output"]) < 120:
        mistakes.append("Output lacks sufficient reasoning depth")

    state["mistakes"] = mistakes
    state["eligibility"] = "PASS" if not mistakes else "FAIL"
    state["iteration"] += 1
    return state


def retrain(state: ResearchAgent) -> ResearchAgent:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Analyze agent mistake and derive a rule."),
        ("human", f"""
Question:
{state['question']}

Mistakes:
{state['mistakes']}

Explain what went wrong and give a correction rule.
""")
    ])
    state["reflection"] = llm.invoke(prompt.format_messages()).content
    return state


def learning(state: ResearchAgent) -> ResearchAgent:
    expected = detect_intent(state["question"])
    rule = f"For this type of question, always use {expected}"
    if rule not in state["learned_rules"]:
        state["learned_rules"].append(rule)
    return state


def final(state: ResearchAgent) -> ResearchAgent:
    return state

def check(state: ResearchAgent) -> Literal["SUCCESS", "FAIL"]:
    return "SUCCESS" if state["eligibility"] == "PASS" else "FAIL"


graph = StateGraph(ResearchAgent)

graph.add_node("input_question", input_question)
graph.add_node("extract_pdf", extract_pdf)
graph.add_node("planner", planner)
graph.add_node("evaluate", evaluation_node)
graph.add_node("retrain", retrain)
graph.add_node("learn", learning)
graph.add_node("final", final)

graph.add_edge(START, "input_question")
graph.add_edge("input_question", "extract_pdf")
graph.add_edge("extract_pdf", "planner")
graph.add_edge("planner", "evaluate")

graph.add_conditional_edges(
    "evaluate",
    check,
    {
        "SUCCESS": "final",
        "FAIL": "retrain"
    }
)

graph.add_edge("retrain", "learn")
graph.add_edge("learn", "planner")
graph.add_edge("final", END)

app = graph.compile()
app.get_graph().draw_mermaid_png(output_file_path="agent_graph.png")


def main():
    st.title(" Self-Improving AI Research Agent")

    q = st.text_input("Research Question")
    pdf = st.file_uploader("Upload Research Paper (PDF)", type=["pdf"])

    if st.button("Run Agent") and q and pdf:
        state = {
            "question": q,
            "pdf": pdf.read(),
            "entire_information": "",
            "output": "",
            "chosen_tool": "",
            "tool_history": [],
            "mistakes": [],
            "learned_rules": [],
            "reflection": "",
            "eligibility": "FAIL",
            "iteration": 0
        }

        result = app.invoke(state)

        st.subheader(" Tool History")
        st.write(result["tool_history"])

        if result["mistakes"]:
            st.subheader(" Mistakes")
            st.write(result["mistakes"])

        if result["reflection"]:
            st.subheader(" Reflection")
            st.write(result["reflection"])

        st.subheader(" Final Output")
        st.write(result["output"])

if __name__ == "__main__":
    main()
