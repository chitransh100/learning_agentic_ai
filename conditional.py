from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=200,
    temperature=0.5,
)

model = ChatHuggingFace(llm=llm)

class Review(TypedDict):
    review: str
    sentiment: str
    issue: str
    tone: str
    emergency: str
    response: str  # final response to send to customer

graph = StateGraph(Review)  # ✅ pass schema

# --- Node 1: Detect Sentiment ---
def sentiment(state: Review) -> dict:
    text = state['review']
    prompt = f"""Read this customer review and classify its sentiment.
Reply with ONLY one word: 'positive' or 'negative'. Nothing else.

Review: {text}

Sentiment:"""
    result = model.invoke(prompt).content.strip().lower()
    # clean up in case LLM adds extra words
    if 'positive' in result:
        sentiment_val = 'positive'
    else:
        sentiment_val = 'negative'
    return {'sentiment': sentiment_val}

# --- Router: decides next node based on sentiment ---
def router(state: Review):
    return state['sentiment']  # returns 'positive' or 'negative'

# --- Node 2: Handle Positive Review ---
def positive(state: Review) -> dict:
    text = state['review']
    prompt = f"""A customer left a positive review. Write a short thank you response.

Review: {text}

Response:"""
    result = model.invoke(prompt).content.strip()
    return {
        'tone': 'happy',
        'issue': 'none',
        'emergency': 'no',
        'response': result
    }

# --- Node 3: Handle Negative Review ---
def negative(state: Review) -> dict:
    text = state['review']

    # detect issue
    issue_prompt = f"""What is the main issue in this negative review? Answer in one short sentence.

Review: {text}

Issue:"""
    issue = model.invoke(issue_prompt).content.strip()

    # detect tone
    tone_prompt = f"""What is the tone of this review? Reply with one word: 'angry', 'sad', or 'frustrated'.

Review: {text}

Tone:"""
    tone = model.invoke(tone_prompt).content.strip().lower()

    # detect emergency
    emergency_prompt = f"""Does this review require urgent attention (e.g. safety issue, legal threat, very angry customer)?
Reply with only 'yes' or 'no'.

Review: {text}

Emergency:"""
    emergency = model.invoke(emergency_prompt).content.strip().lower()
    emergency = 'yes' if 'yes' in emergency else 'no'

    # craft response
    response_prompt = f"""Write a professional and empathetic response to this negative customer review.
Acknowledge their issue and offer help.

Review: {text}

Response:"""
    response = model.invoke(response_prompt).content.strip()

    return {
        'tone': tone,
        'issue': issue,
        'emergency': emergency,
        'response': response
    }

# --- Add Nodes ---
graph.add_node("sentiment", sentiment)
graph.add_node("positive", positive)
graph.add_node("negative", negative)

# --- Edges ---
graph.add_edge(START, "sentiment")
graph.add_conditional_edges("sentiment", router, {
    "positive": "positive",   # if router returns 'positive' → go to positive node
    "negative": "negative"    # if router returns 'negative' → go to negative node
})
#this also works 
# graph.add_conditional_edges("sentiment", router)
graph.add_edge("positive", END)
graph.add_edge("negative", END)

# --- Compile ---
workflow = graph.compile()

# --- Test with a negative review ---
initial_state = {
    "review": "Absolutely terrible experience! The product broke after one day and customer support ignored my emails for a week. I want a refund immediately!",
    "sentiment": "",
    "issue": "",
    "tone": "",
    "emergency": "",
    "response": ""
}

result = workflow.invoke(initial_state)

print(f"Sentiment  : {result['sentiment']}")
print(f"Tone       : {result['tone']}")
print(f"Issue      : {result['issue']}")
print(f"Emergency  : {result['emergency']}")
print(f"Response   : {result['response']}")