from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
import operator
import random

# ── 1. STATE ──────────────────────────────────────────────────────────────────
class State(TypedDict):
    topic: str
    essay: str
    score: int          # 0-10
    iterations: int
    feedback: str
    history: Annotated[list[str], operator.add]   # reducer: appends each turn

# ── 2. NODES ──────────────────────────────────────────────────────────────────

def write_node(state: State) -> dict:
    """First draft writer."""
    draft = f"Draft essay on '{state['topic']}'. (iteration {state['iterations'] + 1})"
    print(f"\n✍️  [write] Writing draft #{state['iterations'] + 1}")
    return {
        "essay": draft,
        "iterations": state["iterations"] + 1,
        "history": [f"Wrote draft #{state['iterations'] + 1}"]
    }

def evaluate_node(state: State) -> dict:
    """Scores the essay. Simulated: score improves each iteration."""
    # Simulate: score gets better each revision (replace with real LLM call)
    score = min(10, 3 + state["iterations"] * 3 + random.randint(0, 1))
    feedback = "Needs more depth and examples." if score < 7 else "Good quality!"
    print(f"🔍 [evaluate] Score: {score}/10 — {feedback}")
    return {
        "score": score,
        "feedback": feedback,
        "history": [f"Score: {score}/10"]
    }

def revise_node(state: State) -> dict:
    """Revises the essay based on feedback."""
    revised = f"Revised essay on '{state['topic']}' (v{state['iterations']}): {state['feedback']}"
    print(f"🔄 [revise] Revising... feedback was: '{state['feedback']}'")
    return {
        "essay": revised,
        "history": [f"Revised based on feedback"]
    }

# ── 3. CONDITIONAL EDGE FUNCTION ──────────────────────────────────────────────

def should_revise(state: State) -> str:
    """
    Conditional edge: routes to 'revise' or 'end'.
    Called after evaluate_node.
    """
    if state["score"] >= 7:
        print(f"✅ Score {state['score']} ≥ 7 → DONE")
        return "done"
    elif state["iterations"] >= 3:
        print(f"⚠️  Max iterations reached → DONE anyway")
        return "done"
    else:
        print(f"🔁 Score {state['score']} < 7 → REVISE")
        return "revise"

# ── 4. BUILD GRAPH ─────────────────────────────────────────────────────────────

builder = StateGraph(State)

# Add nodes
builder.add_node("write",    write_node)
builder.add_node("evaluate", evaluate_node)
builder.add_node("revise",   revise_node)

# Add edges
builder.add_edge(START,      "write")      # start → write
builder.add_edge("write",    "evaluate")   # write → evaluate
builder.add_edge("revise",   "evaluate")   # revise → evaluate (loop back!)

# ⭐ Conditional edge from evaluate
builder.add_conditional_edges(
    "evaluate",             # source node
    should_revise,          # function that returns a string key
    {
        "revise": "revise", # key → next node
        "done":   END       # key → END
    }
)

graph = builder.compile()

# ── 5. RUN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    initial_state = {
        "topic": "Climate Change",
        "essay": "",
        "score": 0,
        "iterations": 0,
        "feedback": "",
        "history": []
    }

    final = graph.invoke(initial_state)

    print("\n" + "="*50)
    print("📄 FINAL ESSAY:", final["essay"])
    print("⭐ FINAL SCORE:", final["score"])
    print("🔢 ITERATIONS:", final["iterations"])
    print("\n📜 HISTORY (reducer collected all steps):")
    for i, h in enumerate(final["history"], 1):
        print(f"  {i}. {h}")