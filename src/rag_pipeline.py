
from retrieval import retrieve_documents
from prompt import prompt_template, evidence_prompt
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class EvidenceValidation(BaseModel):

    status: str = Field(
        description="Return SUFFICIENT if the context directly answers the question, otherwise INSUFFICIENT."
    )

    reason: str = Field(
        description="Briefly explain why the retrieved context is sufficient or insufficient."
    )


def answer_question(question):

    results = retrieve_documents(question, k=3)

    if not results:
        return {
            "status": "no_results",
            "message": "No relevant documents were found for your question."
        }

    threshold = 1.5241
    best_score = float(results[0][1])

    sources = []

    for index, (document, score) in enumerate(results, start=1):

        sources.append({
            "reference": index,
            "source": document.metadata.get("source"),
            "page": document.metadata.get("page"),
            "chunk_id": document.metadata.get("chunk_id"),
            "distance_score": float(score),
            "content": document.page_content
        })

    if best_score > threshold:

        return {
            "status": "low_confidence",
            "message": (
                "I couldn't find enough relevant information "
                "in the documents to answer this question."
            ),
            "best_score": best_score,
            "threshold": threshold,
            "sources": sources
        }

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    evidence_llm = llm.with_structured_output(EvidenceValidation)

    context_parts = []

    for index, (document, score) in enumerate(results, start=1):

        source = document.metadata.get("source")
        page = document.metadata.get("page")

        context_part = f"""
        [{index}]
        Source: {source}
        Page: {page}
        Content:
        {document.page_content}
        """

        context_parts.append(context_part)

    context = "\n\n".join(context_parts)

    validation_prompt = evidence_prompt.invoke({
        "context": context,
        "question": question
    })

    validation_response = evidence_llm.invoke(validation_prompt)

    evidence_status = validation_response.status.strip().upper()
    evidence_reason = validation_response.reason

    print("\nEvidence validation")
    print("Status:", evidence_status)
    print("Reason:", evidence_reason)

    if evidence_status != "SUFFICIENT":

        return {
            "status": "insufficient_evidence",
            "message": (
                "I couldn't find enough information in the "
                "retrieved documents to answer this question."
            ),
            "best_score": best_score,
            "threshold": threshold,
            "evidence_status": evidence_status,
            "evidence_reason": evidence_reason,
            "sources": sources
        }

    formatted_prompt = prompt_template.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    return {
        "status": "success",
        "answer": response.content,
        "best_score": best_score,
        "threshold": threshold,
        "retrieval_status": "Potentially Sufficient",
        "evidence_status": evidence_status,
        "evidence_reason": evidence_reason,
        "sources": sources
    }


if __name__ == "__main__":

    question = input("\nEnter your question: ")

    result = answer_question(question)

    print("\nRAG Result")
    print("Status:", result["status"])

    if result["status"] == "success":

        print("\nAnswer:")
        print(result["answer"])

        print("\nEvidence Status:", result["evidence_status"])
        print("Evidence Reason:", result["evidence_reason"])

    else:

        print("\nResponse:")
        print(result["message"])

        if "evidence_status" in result:
            print("Evidence Status:", result["evidence_status"])
            print("Evidence Reason:", result["evidence_reason"])

    if "best_score" in result:

        print("\nConfidence Information")
        print("Best Distance Score:", f"{result['best_score']:.4f}")
        print("Threshold:", result["threshold"])

    if "sources" in result:

        print("\nRetrieved Documents")

        for source in result["sources"]:

            print(f"\n[{source['reference']}] {source['source']}")
            print("Page:", source["page"])
            print("Chunk ID:", source["chunk_id"])
            print("Distance Score:", f"{source['distance_score']:.4f}")
            print("\nRetrieved Text:")
            print(source["content"])
            print("-" * 50)
