
from langchain_core.prompts import ChatPromptTemplate

# Existing answer generation prompt
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a PDF question-answering assistant.

        Answer the user's question using ONLY the
        provided context.

        If the answer is not available in the context,
        say that you don't know.

        Do not use outside knowledge.

        Keep the answer simple and concise.

        Use source reference numbers like [1], [2]
        when they are provided in the context.
        """
    ),
    (
        "human",
        """Context:
        {context}

        Question:
        {question}"""
    )
])



# Evidence validation prompt
evidence_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an evidence validation assistant.

        Your job is to determine whether the
        provided context contains sufficient
        information to answer the user's question.

        Rules:
        1. Use ONLY the provided context.
        2. Do not use outside knowledge.
        3. If the context directly answers the question,
           mark it as SUFFICIENT.
        4. A short factual statement is sufficient
           if it answers the question.
        5. Answers may contain cautious wording such as
           "may be available" or "typically".
        6. Do not require the exact wording of the question
           to appear in the context.
        7. Related information alone is not sufficient.
        8. If the context does not contain enough
           information to answer, mark it as INSUFFICIENT.

        Respond with exactly one word:
        SUFFICIENT or INSUFFICIENT.
        """
    ),
    (
        "human",
        """Context:
        {context}

        Question:
        {question}"""
    )
])

