import streamlit as st
import faiss
import pickle
import time
import os
import sys
from sentence_transformers import SentenceTransformer

# Add project root to path so we can import config if needed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- CONFIGURATION & ASSETS ---
@st.cache_resource
def load_resources():
    # Load the same model Antigravity used for indexing
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Load the FAISS index
    index = faiss.read_index("./data/vector_store.faiss")
    
    # Load the metadata (the actual text snippets)
    with open("./data/metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
        
    return model, index, metadata

# --- PAGE UI CONFIG ---
st.set_page_config(page_title="Neural Search Engine", page_icon="🧠", layout="wide")

st.markdown("""
    <style>
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    .result-card { background-color: white; color: #111111; padding: 20px; border-radius: 10px; border-left: 5px solid #007bff; margin-bottom: 15px; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); }
    .result-card p { color: #111111 !important; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧠 Semantic Retrieval System")
st.markdown("Enter a concept or question to search the **FAISS-indexed** knowledge base.")

# Load resources
try:
    model, index, metadata = load_resources()
except Exception as e:
    st.error(f"Error loading assets: {e}. Ensure Antigravity has finished the 'Step 2: Vector Embedding' phase.")
    st.stop()

# --- SEARCH INTERFACE ---
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input("", placeholder="e.g., How does inflation impact interest rates?", label_visibility="collapsed")
with col2:
    search_button = st.button("Search")

if query or search_button:
    start_time = time.perf_counter()
    
    # 1. Encode query into the vector space
    query_vector = model.encode([query])
    # Normalize query vector since we used IndexFlatIP with normalized vectors for cosine similarity
    import numpy as np
    faiss.normalize_L2(query_vector)
    
    # 2. Search FAISS index (Top-K = 5)
    D, I = index.search(query_vector.astype(np.float32), k=5)
    
    end_time = time.perf_counter()
    latency = (end_time - start_time) * 1000

    st.write(f"🔍 Found 5 results in **{latency:.2f}ms**")
    st.divider()

    # 3. Display Results
    for i, idx in enumerate(I[0]):
        if idx != -1: # Ensure valid result
            score = D[0][i]
            # Since our metadata is a list of dictionaries with 'text' and 'source_doc_id'
            item = metadata[idx]
            content = item.get("text", "")
            source_id = item.get("source_doc_id", "Unknown")
            
            st.markdown(f"""
                <div class="result-card">
                    <small style="color: #6c757d;">Result #{i+1} | Source Doc ID: {source_id} | Cosine Similarity Score: {score:.4f}</small>
                    <p style="margin-top: 10px; font-size: 1.1em; color: #111111;">{content}</p>
                </div>
                """, unsafe_allow_html=True)

# --- SIDEBAR INFO ---
with st.sidebar:
    st.header("System Specs")
    st.info("""
    - **Engine:** FAISS IndexFlatIP (Cosine Similarity)
    - **Model:** all-MiniLM-L6-v2 (384-d)
    - **Latency Target:** <15ms
    """)
    st.success("Connected to Vector Store")
