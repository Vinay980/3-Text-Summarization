
import validators
import streamlit as st

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import (
    YoutubeLoader,
    UnstructuredURLLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


## Streamlit APP
st.set_page_config(
    page_title="LangChain: Summarize Text From YT or Website",
    page_icon="🦜"
)

st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")


## Get the Groq API Key and URL (YT or website) to be summarized
with st.sidebar:
    groq_api_key = st.text_input(
        "Groq API Key",
        value="",
        type="password"
    )

generic_url = st.text_input(
    "URL",
    label_visibility="collapsed"
)


## Prompt Template
prompt_template = """
Provide a summary of the following content in 300 words:

Content: {text}
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)


## Summarization
if st.button("Summarize the Content from YT or Website"):

    ## Validate all the inputs
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information to get started")

    elif not validators.url(generic_url):
        st.error(
            "Please enter a valid URL. It can be a YT video URL or website URL"
        )

    else:
        try:
            with st.spinner("Waiting..."):

                ## Initialize Groq LLM
                llm = ChatGroq(
                    model="openai/gpt-oss-120b",
                    temperature=0,
                    groq_api_key=groq_api_key
                )

                ## Loading the website or YouTube video data
                if "youtube.com" in generic_url or "youtu.be" in generic_url:

                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False,
                        language=["en"]
                    )

                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"
                        }
                    )

                docs = loader.load()

                if not docs:
                    st.error("No content found at the provided URL.")
                    st.stop()

                ## Split documents into smaller chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=2000,
                    chunk_overlap=200
                )

                split_docs = text_splitter.split_documents(docs)

                st.write(f"Total chunks: {len(split_docs)}")

                ## Chain For Summarization
                chain = load_summarize_chain(
                    llm,
                    chain_type="map_reduce",
                    map_prompt=prompt,
                    combine_prompt=prompt
                )

                ## Execute summarization chain
                response = chain.invoke(
                    {"input_documents": split_docs}
                )

                output_summary = response["output_text"]

                st.success(output_summary)

        except Exception as e:
            st.exception(f"Exception: {e}")
