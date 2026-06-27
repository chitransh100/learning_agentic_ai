# ============================================================
# PART B: FAULT TOLERANCE DEMONSTRATION
# ============================================================
# Goal: Simulate a workflow crash mid-execution, then RESUME it
# exactly from where it crashed (instead of restarting from Step 1).
#
# NOTE (from lecture): The instructor ran this in Google Colab because
# Keyboard Interrupt wasn't working reliably for him in VS Code.
# It may work fine in your local environment.
# ============================================================

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

import time

# 1. Define State for the fault-tolerance demo
class StepState(TypedDict):
    input: str
    step1: str
    step2: str
    step3: str

# 2. Define Node Functions (simple print statements + a deliberate delay in Step 2)
def step_1(state: StepState) -> StepState:
    print("Step 1 executed")
    state['step1'] = 'done'
    return state

def step_2(state: StepState) -> StepState:
    print("Step 2 started... will take 30 seconds")
    time.sleep(30)  # Simulating a long-running task
    print("Step 2 executed")
    state['step2'] = 'done'
    return state

def step_3(state: StepState) -> StepState:
    print("Step 3 executed")
    state['step3'] = 'done'
    return state

# 3. Build the Graph
fault_graph = StateGraph(StepState)

fault_graph.add_node('step_1', step_1)
fault_graph.add_node('step_2', step_2)
fault_graph.add_node('step_3', step_3)

fault_graph.add_edge(START, 'step_1')
fault_graph.add_edge('step_1', 'step_2')
fault_graph.add_edge('step_2', 'step_3')
fault_graph.add_edge('step_3', END)

# 4. Attach Checkpointer and Compile
fault_checkpointer = MemorySaver()
fault_workflow = fault_graph.compile(checkpointer=fault_checkpointer)

# 5. Invoke the workflow with a Thread ID
fault_config = {'configurable': {'thread_id': '1'}}

# --- SIMULATE A CRASH ---
# While Step 2 is sleeping (within the 30-second delay), manually
# interrupt execution here (e.g., Kernel -> Interrupt in Jupyter/Colab,
# or Ctrl+C in a terminal). This mimics a real-world crash
# (server going down, API failing, process killed, etc.)
fault_workflow.invoke({'input': 'start'}, config=fault_config)

# 6. Inspect State AFTER the crash
# Expected: input='start', step1='done', but step2 is NOT set
# (confirms the crash happened during Step 2's execution)
print(fault_workflow.get_state(fault_config))

# Full history at this point should show 3 snapshots:
#   1. Empty state            -> next node: step_1 (actually "Start")
#   2. input='start'          -> next node: step_1
#   3. input='start', step1='done' -> next node: step_2 (crash point)
print(fault_workflow.get_state_history(fault_config))

# 7. RESUME the workflow from the exact point of the crash
#    Passing `None` as input + the SAME thread_id tells LangGraph
#    to resume from the last saved checkpoint, NOT restart from Step 1.
resumed_result = fault_workflow.invoke(None, config=fault_config)
print(resumed_result)
# Expected behavior: execution picks up directly from Step 2
# (runs the 30s delay again, this time without interruption),
# then proceeds to Step 3, and completes successfully.

# 8. Confirm Final State after successful resume
# Expected: input='start', step1='done', step2='done', step3='done'
print(fault_workflow.get_state(fault_config))

# Full history should now show 5 snapshots total, each correctly
# tracking the "next node to execute" at every stage.
print(fault_workflow.get_state_history(fault_config))