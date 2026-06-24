from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.5,
)

model = ChatHuggingFace(llm=llm)

class LLMState(TypedDict):
    question: str
    response: str

graph = StateGraph(LLMState)

def question(state: LLMState) -> LLMState:
    state['response'] = model.invoke(state['question']).content  # no .content here
    return state

graph.add_node("question", question)
graph.add_edge(START, 'question')
graph.add_edge('question', END)

workflow = graph.compile()

Initial_state = {
    'question': "hi what model are you?",
    'response': ""
}

result = workflow.invoke(Initial_state)
print(result['response'])