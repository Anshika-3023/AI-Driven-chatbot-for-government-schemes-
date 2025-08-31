import streamlit as st
import json
from sentence_transformers import SentenceTransformer, util

# -------------------
# Load Model & Data
# -------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_data
def load_data():
    with open("schemes.json", "r", encoding="utf-8") as f:
        schemes = json.load(f)
    scheme_texts = [
        f"{s['scheme']} - {s['benefits']} - {s['eligibility']}" for s in schemes
    ]
    return schemes, scheme_texts

model = load_model()
schemes, scheme_texts = load_data()
scheme_embeddings = model.encode(scheme_texts, convert_to_tensor=True)

# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="Govt Schemes Chatbot", page_icon="🤖")
st.title("🤖 AI Chatbot for Government Schemes 🇮🇳")
st.write("Ask me about **government schemes** (benefits, eligibility, how to apply).")

# Chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

user_query = st.text_input("You:", "")

if user_query:
    # Add user query to chat history
    st.session_state["messages"].append(("user", user_query))

    # Find best matching scheme
    query_embedding = model.encode(user_query, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(query_embedding, scheme_embeddings)[0]
    best_match = scores.argmax().item()
    scheme = schemes[best_match]

    # Generate response
    response = f"""
    **{scheme['scheme']}**
    - **Eligibility:** {scheme['eligibility']}
    - **Benefits:** {scheme['benefits']}
    - **Application:** {scheme['application']}
    """
    st.session_state["messages"].append(("bot", response))

# Display chat
for sender, msg in st.session_state["messages"]:
    if sender == "user":
        st.markdown(f"👩‍💻 **You:** {msg}")
    else:
        st.markdown(f"🤖 **Bot:** {msg}")
