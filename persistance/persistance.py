from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace  # or any other LLM provider
import time
from dotenv import load_dotenv

# ============================================================
# PART A: JOKE GENERATOR WORKFLOW (Persistence + Time Travel)
# ============================================================

load_dotenv()

# 1. Initialize LLM
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=100,
    temperature=0.5,
)

model = ChatHuggingFace(llm=llm)

# 2. Define State
class JokeState(TypedDict):
    topic: str
    joke: str
    explanation: str

# 3. Define Node Functions
def generate_joke(state: JokeState) -> JokeState:
    prompt = f"Generate a joke on the topic {state['topic']}"
    response = llm.invoke(prompt)
    state['joke'] = response.content
    return state

def generate_explanation(state: JokeState) -> JokeState:
    prompt = f"Write an explanation for the joke - {state['joke']}"
    response = llm.invoke(prompt)
    state['explanation'] = response.content
    return state

# 4. Build the Graph
graph = StateGraph(JokeState)

graph.add_node('generate_joke', generate_joke)
graph.add_node('generate_explanation', generate_explanation)

graph.add_edge(START, 'generate_joke')
graph.add_edge('generate_joke', 'generate_explanation')
graph.add_edge('generate_explanation', END)

# 5. Create Checkpointer and Compile with Persistence
checkpointer = MemorySaver()
workflow = graph.compile(checkpointer=checkpointer)

# 6. Invoke with a Thread ID
config1 = {'configurable': {'thread_id': '1'}}
result1 = workflow.invoke({'topic': 'pizza'}, config=config1)
print(result1)

# 7. Invoke again with a different topic and Thread ID
config2 = {'configurable': {'thread_id': '2'}}
result2 = workflow.invoke({'topic': 'pasta'}, config=config2)
print(result2)

# 8. Retrieve Final State for a Thread
print(workflow.get_state(config1))
print(workflow.get_state(config2))

# 9. Retrieve Full Intermediate History for a Thread
print(workflow.get_state_history(config1))
print(workflow.get_state_history(config2))

# 10. TIME TRAVEL: Replay from a specific checkpoint
#     (copy checkpoint_id from get_state_history output, where topic='pizza' but joke not yet generated)
checkpoint_id = "<copied_checkpoint_id>"
replay_config = {'configurable': {'thread_id': '1', 'checkpoint_id': checkpoint_id}}

print(workflow.get_state(replay_config))          # confirms intermediate state at that checkpoint
new_result = workflow.invoke(None, config=replay_config)  # replays from that checkpoint
print(new_result)

# 11. TIME TRAVEL + STATE UPDATE: Change state value at a checkpoint, then replay
workflow.update_state(replay_config, {'topic': 'samosa'})

# IMPORTANT: fetch the NEW checkpoint_id created by update_state (not the old one)
new_history = workflow.get_state_history(config1)
# ... locate the new branch's checkpoint_id with topic='samosa' ...
new_checkpoint_id = "<new_checkpoint_id_with_samosa>"

updated_config = {'configurable': {'thread_id': '1', 'checkpoint_id': new_checkpoint_id}}
final_result = workflow.invoke(None, config=updated_config)
print(final_result)


