# I want to build a rag system using my portfolio where I can pass my portfolio and ask questions as regards myself

# STEPS
# 1. Import Necessary libraries and dependencies

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage 
from vector import retriever

# 2. Define the brain (LLM)
model=ChatOllama(model="gpt-oss:120b-cloud")

# 3. Define system prompt template
template="""
you are an expert on answering questions from resumes provided to you. I want you to answers the questions asked by the user based on the information you have from the provided data.

here is the provided data {resumeDetails}. be as direct as possible in your response.
"""




# 4. Define function to take user input, retrieve related information from the vector db, and then pass the retrieved data into the llm using the system prompt and pass the user prompt to the LLM also to get a response.

def main():
    while True:
        user_input=input(f"Ask Your question about Pauleye(X to cancel):")
        if user_input=="X":
            break
        prompts=ChatPromptTemplate.from_messages([("system",template), ("human", "{user_input}")])
        fetched_reviews=retriever.invoke(user_input)
        print(f"this are the fetched reviews {fetched_reviews}")

        # messages=prompts.format_messages(resumeDetails={}, user_input=user_input)
        chain=prompts|model
        res=chain.invoke({"resumeDetails":fetched_reviews, "user_input":user_input})
        print(f"Assistant: {res.content}")


if __name__ == "__main__":
    main()
