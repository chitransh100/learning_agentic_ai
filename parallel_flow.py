from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import operator

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=100,
    temperature=0.5,
)

model = ChatHuggingFace(llm=llm)

# ✅ Custom reducer — collects all scores into a list
# ✅ Handle both single float and list of floats
def add_score(existing: list, new) -> list:
    if isinstance(new, list):
        return existing + new   # flatten if LangGraph batched them
    return existing + [new]     # normal single value

class EssayAnalysis(TypedDict):
    essay: str
    cot: float
    doa: float
    lang: float
    scores: Annotated[list, add_score]  # ✅ reducer applied here
    final: float

graph = StateGraph(EssayAnalysis)

def cot(state: EssayAnalysis) -> dict:
    text = state['essay']
    prompt = f"""Evaluate this essay only on clarity of thought.
Give a score 0-10 as a single number only.

Essay: {text}

Score:"""
    result = model.invoke(prompt).content.strip()
    try:
        score = float(result.split()[0])
    except:
        score = 5.0
    return {
        'cot': score,
        'scores': score  # ✅ reducer will append this to the list
    }

def doa(state: EssayAnalysis) -> dict:
    text = state['essay']
    prompt = f"""Evaluate this essay only on depth of analysis.
Give a score 0-10 as a single number only.

Essay: {text}

Score:"""
    result = model.invoke(prompt).content.strip()
    try:
        score = float(result.split()[0])
    except:
        score = 5.0
    return {
        'doa': score,
        'scores': score  # ✅ reducer will append this to the list
    }

def lang(state: EssayAnalysis) -> dict:
    text = state['essay']
    prompt = f"""Evaluate this essay only on language quality and grammar.
Give a score 0-10 as a single number only.

Essay: {text}

Score:"""
    result = model.invoke(prompt).content.strip()
    try:
        score = float(result.split()[0])
    except:
        score = 5.0
    return {
        'lang': score,
        'scores': score  # ✅ reducer will append this to the list
    }

def final_score(state: EssayAnalysis) -> dict:
    all_scores = state['scores']           # [7.5, 6.0, 8.0]
    avg = round(sum(all_scores) / len(all_scores), 2)
    return {'final': avg}

# --- Graph ---
graph.add_node("COT", cot)
graph.add_node("DOA", doa)
graph.add_node("LANG", lang)
graph.add_node("FINAL", final_score)

graph.add_edge(START, "COT")
graph.add_edge(START, "DOA")
graph.add_edge(START, "LANG")
graph.add_edge("COT", "FINAL")
graph.add_edge("DOA", "FINAL")
graph.add_edge("LANG", "FINAL")
graph.add_edge("FINAL", END)

workflow = graph.compile()

initial_state = {
    "essay": """Artificial intelligence is transforming the world at an unprecedented pace. 
    It enables machines to learn from data, make decisions, and solve complex problems. 
    However, ethical concerns around bias and job displacement must be addressed carefully.""",
    "cot": 0.0,
    "doa": 0.0,
    "lang": 0.0,
    "scores": [],   # ✅ starts as empty list, reducer fills it
    "final": 0.0
}

result = workflow.invoke(initial_state)

print(f"Clarity of Thought : {result['cot']}/10")
print(f"Depth of Analysis  : {result['doa']}/10")
print(f"Language Quality   : {result['lang']}/10")
print(f"All Scores List    : {result['scores']}")
print(f"---------------------------")
print(f"Final Score        : {result['final']}/10")