# 🦜 YouTube & Website Text Summarizer

Turn long-form YouTube videos and website articles into concise, readable summaries using **LangChain, Groq, and Streamlit**.

This project demonstrates how to build a URL-based summarization workflow: validate a URL, extract its content, split large documents into manageable chunks, and summarize those chunks with a **Map-Reduce chain**.

> **Learning project:** Built to explore document loading, text splitting, prompt templates, LLM integration, and Map-Reduce summarization with LangChain.

---

## ✨ What the application does

- Accepts a YouTube video URL or a website URL.
- Validates the submitted URL before processing.
- Extracts YouTube transcript text using LangChain's `YoutubeLoader`.
- Extracts webpage content using `UnstructuredURLLoader`.
- Splits long content into chunks using `RecursiveCharacterTextSplitter`.
- Uses a Groq-hosted language model to summarize the content.
- Displays the generated summary in a Streamlit interface.

## 🖥️ Application workflow

```mermaid
flowchart TD
    A[User enters URL and Groq API key] --> B{Valid URL and API key?}
    B -- No --> C[Show validation error]
    B -- Yes --> D{YouTube URL?}
    D -- Yes --> E[YoutubeLoader]
    D -- No --> F[UnstructuredURLLoader]
    E --> G[Extracted documents]
    F --> G
    G --> H[RecursiveCharacterTextSplitter]
    H --> I[Document chunks]
    I --> J[Map-Reduce summarization chain]
    J --> K[Groq LLM]
    K --> L[Display summary in Streamlit]
```

## 🧰 Tech stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Streamlit | Web interface |
| LangChain | Orchestrates the summarization workflow |
| Groq | Hosts the language model |
| `openai/gpt-oss-120b` | Model configured through ChatGroq |
| YouTubeLoader | Loads YouTube transcript content |
| UnstructuredURLLoader | Extracts content from web pages |
| RecursiveCharacterTextSplitter | Splits long documents into chunks |
| PromptTemplate | Defines the summarization instructions |
| validators | Performs basic URL validation |

## 🧠 Concepts to learn

Use this project as a guided learning exercise. The priorities below indicate what to understand first.

| Topic | Priority | What to understand |
|---|---|---|
| LangChain document loaders | **VERY HIGH** | How URLs, webpages, and YouTube transcripts become Documents |
| Text splitting | **VERY HIGH** | Chunk size, chunk overlap, and why long content is split |
| Map-Reduce summarization | **VERY HIGH** | How individual chunks are summarized and then combined |
| Prompt templates | **HIGH** | How instructions and document text are passed to the model |
| Groq and ChatGroq | **HIGH** | How to configure and invoke a hosted chat model |
| Streamlit | **HIGH** | Inputs, sidebar configuration, buttons, spinners, and output |
| URL validation and error handling | **MEDIUM** | How to handle invalid URLs and loading failures |
| Summarization evaluation | **MEDIUM** | How to check factual consistency, coverage, and usefulness |

### How Map-Reduce summarization works

The application uses `load_summarize_chain(..., chain_type="map_reduce")`.

1. **Map:** The chain processes the document chunks and generates intermediate summaries.
2. **Reduce:** The chain combines the intermediate results into a final summary.
3. **Output:** The application displays the final text returned by the chain.

The same prompt template is supplied as both `map_prompt` and `combine_prompt` in the current implementation. The prompt asks the model to provide a summary in approximately 300 words.

## 📁 Project structure

```text
3-Text-Summarization/
├── app.py             # Streamlit application and summarization pipeline
├── requirements.txt   # Python dependencies
├── pyproject.toml     # Project metadata and uv build configuration
├── .python-version    # Python version configured for the project
├── .env.example       # Example Groq API key variable
├── .gitignore         # Files excluded from Git
└── README.md
```

## ⚙️ Getting started

### Prerequisites

- Python version compatible with the project's dependencies (the repository currently specifies **Python 3.14** in `.python-version` and `pyproject.toml`).
- [uv](https://docs.astral.sh/uv/) or pip.
- A [Groq API key](https://console.groq.com/keys).
- Internet access to retrieve the target webpage or YouTube transcript.

> **Python compatibility note:** Some third-party packages may take time to support a newly released Python version. If installation fails on Python 3.14, use a Python version supported by the installed LangChain and Unstructured dependencies, and update the project's Python-version metadata to match your tested environment.

### 1. Clone the repository

```bash
git clone https://github.com/Vinay980/3-Text-Summarization.git
cd 3-Text-Summarization
```

### 2. Create and activate a virtual environment

**Using uv (recommended):**

```bash
uv venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

The repository uses `requirements.txt` for its dependency list.

With uv:

```bash
uv pip install -r requirements.txt
```

Or with pip:

```bash
python -m pip install -r requirements.txt
```

### 4. Configure your Groq API key

The current application asks for the API key directly in the Streamlit sidebar. You do not need to create a `.env` file to run the current version.

You can use `.env.example` as a reference for the variable name:

```env
GROQ_API_KEY=your_groq_api_key_here
```

**Important:** The current `app.py` reads the key from the Streamlit password input and passes it to `ChatGroq`. It does not automatically load `.env`. Never commit a real API key or upload it to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open it in your browser.

## 🚀 How to use

1. Start the application.
2. Enter your Groq API key in the sidebar.
3. Paste a YouTube video URL or a publicly accessible website URL into the URL field.
4. Select **Summarize the Content from YT or Website**.
5. Wait while the application loads the content, splits it into chunks, and runs the summarization chain.
6. Read the generated summary in the application.

### Supported input examples

- YouTube: `https://www.youtube.com/watch?v=VIDEO_ID`
- YouTube short URL: `https://youtu.be/VIDEO_ID`
- Website: `https://example.com/article`

The examples are URL formats only; the target video or page must be publicly accessible and provide extractable content.

## 🔍 Understanding the implementation

The main workflow is implemented in `app.py`.

### 1. URL validation

The app checks that both the Groq API key and URL are present, then uses `validators.url()` for basic URL validation.

### 2. Model initialization

```python
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    groq_api_key=groq_api_key
)
```

This configures the Groq-hosted model through LangChain's `ChatGroq` integration. The model identifier contains the word `openai`, but the application connects through **Groq**, not the OpenAI API.

### 3. Content loading

- YouTube URLs are handled by `YoutubeLoader.from_youtube_url()`.
- Other URLs are handled by `UnstructuredURLLoader`.

The loaders return LangChain Document objects for downstream processing.

### 4. Text splitting

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200
)
```

The current configuration creates chunks of up to 2,000 characters with 200 characters of overlap. Overlap helps preserve context between adjacent chunks.

### 5. Summarization chain

```python
chain = load_summarize_chain(
    llm,
    chain_type="map_reduce",
    map_prompt=prompt,
    combine_prompt=prompt
)
```

The chain summarizes the split documents and combines the intermediate summaries.

### 6. Running the chain

```python
response = chain.invoke({"input_documents": split_docs})
output_summary = response["output_text"]
```

The application retrieves the final summary from `output_text` and displays it in Streamlit.

## ⚠️ Current implementation notes

This README describes the code currently present in the repository. A few things to keep in mind:

- The application accepts a URL, not a direct text or file upload.
- The summary length is requested through the prompt; it is not a strict word-count guarantee.
- YouTube summarization depends on an accessible transcript in the requested language.
- Some websites block automated extraction or render their content with JavaScript, so loading may fail.
- The website loader is currently configured with `ssl_verify=False`. This disables TLS certificate verification and should be revisited before using the app beyond local experimentation.
- The current `requirements.txt` includes packages beyond those directly imported by this application. You can simplify it after testing a minimal dependency set.
- The current project metadata declares Python `>=3.14`, while dependency compatibility should be verified in the environment where you run the project.

## 🛠️ Suggested improvements

These are potential next steps, not features claimed to be implemented:

- Add direct text, PDF, and document upload support.
- Allow users to choose summary length and style.
- Add separate prompts for map and reduce stages.
- Display extracted source content and chunk information.
- Add support for more languages and transcript options.
- Add retries, timeouts, and clearer loader-specific error messages.
- Remove `ssl_verify=False` and use secure TLS verification.
- Add tests for URL validation, loading, and summarization.
- Evaluate summaries for factual consistency and information coverage.
- Add caching to avoid reprocessing the same URL.
- Separate the summarization logic from the Streamlit UI so it can later be exposed through FastAPI.

## 📚 Learning outcomes

After exploring this project, you should be able to explain:

- How LangChain document loaders work.
- Why large documents are split before summarization.
- How chunk size and overlap affect document processing.
- How a Map-Reduce chain summarizes long content.
- How to connect a Groq-hosted LLM to a LangChain application.
- How Streamlit can provide a simple interface for an LLM-powered application.

## 👨‍💻 Author

**Vinay Kumar Mahto**  
Frontend Developer | Exploring Generative AI, Agentic AI, and Full-Stack AI

- GitHub: [Vinay980](https://github.com/Vinay980)
- Portfolio: [vinaykumarmahto.vercel.app](https://vinaykumarmahto.vercel.app)

---

If you find this project useful for learning LangChain summarization, feel free to ⭐ the repository.
