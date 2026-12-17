import streamlit as st
import sys
from pathlib import Path

# Add src folder to Python import path
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

# Import RAG function
from rag_pipeline import answer_question


# Page configuration
st.set_page_config(
    page_title="Document Navigator",
    page_icon="🗃️",
    layout="wide"
)


# Title and description
st.title("🗃️ Document Navigator")

st.write(
    "A Transparent RAG Assistant "
    "for PDF Question Answering"
)


# Question input
question = st.text_input(
    "Ask a question about your documents:"
)


# Submit and Clear buttons
col1, col2 = st.columns([1, 1])

with col1:

    submit = st.button("Submit")

with col2:

    clear = st.button("Clear")

if clear:

    st.session_state.pop("rag_result", None)

    st.rerun()


if submit:

    if question.strip():

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            result = answer_question(question)

        st.session_state["rag_result"] = result

    else:

        st.warning("Please enter a question before submitting.")


# Display result
# Display result
if "rag_result" in st.session_state:

    result = st.session_state["rag_result"]

    status = result["status"]

    # CASE 1: Successful answer
    if status == "success":

        st.success("Answer generated successfully!")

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


    # CASE 2: Low confidence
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


    # CASE 3: Insufficient evidence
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


    # CASE 4: No results
    elif status == "no_results":

        st.error(result["message"])


    # Retrieval transparency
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