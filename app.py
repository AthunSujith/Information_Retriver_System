import streamlit as st
from src.helper import doc_saver,build_vector_store,search_chain



def user_input(user_question):
    response = st.session_state.conversation({'question': user_question})
    st.session_state.chatHistory = response['chat_history']
    for i, message in enumerate(st.session_state.chatHistory):
        if i%2 == 0:
            st.write("User: ", message.content)
        else:
            st.write("Reply: ", message.content)


def main():
    st.set_page_config("Information Retrieval")
    st.header("Information Retrieval System💁")

    user_question = st.text_input("Ask a question")

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chatHistory" not in st.session_state:
        st.session_state.chatHistory = None
    if user_question:
        user_input(user_question)

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
                st.stop()

            with st.spinner("Processing..."):
                doc_saver(pdf_docs)
                st.session_state.vector_store = build_vector_store()
                st.success("Done")

    
    
    

    if user_question:
        user_input(user_question)



def user_input(user_question):
    if "vector_store" not in st.session_state:
        st.warning("Please upload and process documents first.")
        return

    result = search_chain(
        st.session_state.vector_store,
        user_question
    )

    st.subheader("Answer")
    st.write(result.answer)

    st.caption(f"Grounded: {result.grounded}")

if __name__ == "__main__":
    main()