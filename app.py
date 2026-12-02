import streamlit as st
from src.rag import BookAssistant
from src.calculator import calculate_expression

st.set_page_config(
    page_title="EDIO | Electronics Book Assistant",
    page_icon="📘",
    layout="wide"
)

st.title("📘 Electronics Book Assistant")
st.caption("A citation-first study assistant for electronics students")


@st.cache_resource
def get_assistant():
    return BookAssistant()


# Load the shared assistant instance
assistant = get_assistant()


# Sidebar
with st.sidebar:
    st.header("Knowledge base")

    st.write(
        "Place the two Fiore textbook PDFs in `data/books/` "
        "(local only; never commit them)."
    )

    if st.button("Build / refresh index", type="primary"):
        with st.spinner(
            "Extracting, chunking and indexing textbook pages..."
        ):
            try:
                count = assistant.build_index()

                # Clear the cached assistant so the index is reloaded
                st.cache_resource.clear()

                st.success(f"Successfully indexed {count} text chunks.")

                # Reload the application with the updated index
                st.rerun()

            except Exception as e:
                st.error(f"Indexing failed: {e}")

    st.divider()

    st.caption(
        "Answers are grounded in indexed textbook passages. "
        "Always verify important calculations."
    )


# Application tabs
tab_chat, tab_calc, tab_about = st.tabs(
    ["Book chat", "Calculator", "About"]
)


# --------------------------------------------------
# BOOK CHAT
# --------------------------------------------------

with tab_chat:

    st.subheader("Ask the Electronics Book Assistant")

    question = st.text_area(
        "Ask an electronics question",
        placeholder=(
            "Explain Kirchhoff’s voltage law and show the textbook page."
        ),
        height=100
    )

    if st.button(
        "Ask",
        type="primary",
        disabled=not question.strip()
    ):

        with st.spinner(
            "Searching the textbooks and preparing a cited answer..."
        ):

            try:
                result = assistant.answer(question)

                st.markdown(result["answer"])

                st.subheader("Retrieved sources")

                for item in result["sources"]:

                    with st.expander(
                        f'{item["document"]} · PDF page '
                        f'{item["page"]} · score {item["score"]:.3f}'
                    ):

                        st.write(item["text"])

            except Exception as e:
                st.error(f"Unable to generate an answer: {e}")


# --------------------------------------------------
# CALCULATOR
# --------------------------------------------------

with tab_calc:

    st.subheader("Checked numerical calculation")

    expr = st.text_input(
        "Expression",
        placeholder="(12 - 5) / 2"
    )

    if st.button(
        "Calculate",
        disabled=not expr.strip()
    ):

        try:
            result = calculate_expression(expr)

            st.success(f"Result: {result}")

            st.caption(
                "This evaluates the expression only. "
                "Enter and verify the textbook formula separately."
            )

        except Exception as e:
            st.error(f"Calculation error: {e}")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

with tab_about:

    st.markdown("""
    ### Retrieval Pipeline

    PDF extraction → Page-aware chunks → Sentence embeddings + BM25
    → Reciprocal-rank fusion → Cross-encoder reranking → Cited answer.

    ### Numerical Calculator

    Numerical expressions are evaluated using SymPy.

    ### Knowledge Base

    The assistant uses the locally indexed Fiore electronics textbooks.
    Retrieved passages include textbook names and PDF page references.
    """)