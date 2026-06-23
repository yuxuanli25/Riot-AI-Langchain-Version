"""LangChain configuration and initialization."""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.globals import set_verbose, set_debug

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RIOT_API_KEY = os.getenv("RIOT_API_KEY")

# Set LangChain verbosity for debugging
set_verbose(True)


def get_chat_model(
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    streaming: bool = False,
) -> ChatOpenAI:
    """Get a configured ChatOpenAI instance."""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        streaming=streaming,
        api_key=OPENAI_API_KEY,
    )


def get_embeddings_model() -> OpenAIEmbeddings:
    """Get OpenAI embeddings model."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY,
    )


# Default instances
llm = get_chat_model()
llm_streaming = get_chat_model(streaming=True)
embeddings = get_embeddings_model()
