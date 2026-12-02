import streamlit as st
from pathlib import Path
from src.rag import BookAssistant
from src.calculator import calculate_expression

st.set_page_config(page_title="EDIO | Electronics Book Assistant", page_icon="📘", layout="wide")
st.title("📘 Electronics Book Assistant")
st.caption("A citation-first study assistant for electronics students")
with st.sidebar:
    st.header("Knowledge base")
    st.write("Place the two Fiore textbook PDFs in `data/books/` (local only; never commit them).")
    if st.button("Build / refresh index", type="primary"):
        with st.spinner("Extracting, chunking and indexing textbook pages..."):
            try:
                assistant = BookAssistant()
                count = assistant.build_index()
                st.success(f"Indexed {count} text chunks.")
            except Exception as e:
                st.error(str(e))
    st.divider()
    st.caption("Answers are grounded in indexed textbook passages. Always verify important calculations.")

@st.cache_resource
def get_assistant():
    return BookAssistant()

assistant = get_assistant()
tab_chat, tab_calc, tab_about = st.tabs(["Book chat", "Calculator", "About"])
with tab_chat:
    question = st.text_area("Ask an electronics question", placeholder="Explain Kirchhoff’s voltage law and show the textbook page.", height=100)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Searching the textbooks and preparing a cited answer..."):
            try:
                result = assistant.answer(question)
                st.markdown(result["answer"])
                st.subheader("Retrieved sources")
                for item in result["sources"]:
                    with st.expander(f'{item["document"]} · PDF page {item["page"]} · score {item["score"]:.3f}'):
                        st.write(item["text"])
            except Exception as e:
                st.error(str(e))
with tab_calc:
    st.subheader("Checked numerical calculation")
    expr = st.text_input("Expression", placeholder="(12 - 5) / 2")
    if st.button("Calculate", disabled=not expr.strip()):
        try:
            st.success(f"Result: {calculate_expression(expr)}")
            st.caption("This evaluates the expression only. Enter and verify the textbook formula separately.")
        except Exception as e:
            st.error(str(e))
with tab_about:
    st.markdown("""
    **Retrieval pipeline:** PDF extraction → page-aware chunks → sentence embeddings + BM25 → reciprocal-rank fusion → cross-encoder reranking → cited answer.

    The app refuses to invent a textbook citation when retrieval confidence is low. Numerical expressions are evaluated with SymPy.
    """)
