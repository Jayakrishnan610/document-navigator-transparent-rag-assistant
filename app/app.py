import streamlit as st
import sys
from pathlib import Path

# Set up path to import files from src
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from rag_pipeline import answer_question


st.set_page_config(
    page_title="Document Navigator",
    page_icon="🗃️",
    layout="wide"
)


st.title("🗃️ Document Navigator")

st.write(
    "A Transparent RAG Assistant "
    "for PDF Question Answering"
)


question = st.text_input(
    "Ask a question about your documents:"
)


col1, col2 = st.columns(2)

with col1:
    submit = st.button("Submit")

with col2:
    clear = st.button("Clear")


if clear:
    st.session_state.pop("rag_result", None)
    st.rerun()


if submit:
    if question.strip():
        with st.spinner("Searching documents..."):
            result = answer_question(question)

        st.session_state["rag_result"] = result
    else:
        st.warning("Please enter a question first.")


# Show the answer and retrieval details
if "rag_result" in st.session_state:

    result = st.session_state["rag_result"]
    status = result["status"]

    if status == "success":

        st.success("Answer generated!")

        st.subheader("Generated Answer")
        st.write(result["answer"])

        st.subheader("Confidence Information")

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Distance Score",
            f"{result['best_score']:.4f}"
        )

        col2.metric(
            "Threshold",
            result["threshold"]
        )

        st.subheader("Evidence Validation")
        st.success(result["evidence_status"])


    elif status == "low_confidence":

        st.warning(result["message"])

        st.subheader("Confidence Information")

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Distance Score",
            f"{result['best_score']:.4f}"
        )

        col2.metric(
            "Threshold",
            result["threshold"]
        )


    elif status == "insufficient_evidence":

        st.warning(result["message"])

        st.subheader("Confidence Information")

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Distance Score",
            f"{result['best_score']:.4f}"
        )

        col2.metric(
            "Threshold",
            result["threshold"]
        )

        st.subheader("Evidence Validation")
        st.error(result["evidence_status"])


    elif status == "no_results":

        st.error(result["message"])


    # Show the retrieved documents and their scores
    if "sources" in result and result["sources"]:

        st.subheader("Retrieval Transparency")

        for source in result["sources"]:

            with st.expander(
                f"[{source['reference']}] {source['source']}"
            ):

                st.write("Page:", source["page"])
                st.write("Chunk ID:", source["chunk_id"])

                st.write(
                    "Distance Score:",
                    f"{source['distance_score']:.4f}"
                )

                st.write("Retrieved Text:")
                st.write(source["content"])
