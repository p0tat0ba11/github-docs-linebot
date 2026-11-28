from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ==================================
# GitHub Loader Configuration
# ==================================

GITHUB_API_URL = "https://api.github.com"
GITHUB_OWNER = "p0tat0ba11"
GITHUB_REPO = "p0tat0ba11.github.io"
GITHUB_DIR_PATH = "_posts"

# ==================================
# RAG Engine Configuration
# ==================================

EMBEDDING_MODEL = "gemini-embedding-2"
LLM_MODEL = "gemini-3.6-flash"

MAX_HISTORY_LENGTH = 20

# ==================================
# RAG Prompts
# ==================================

CONTEXTUALIZE_PROMPT = (
    "Given a chat history and the latest user question which might reference context "
    "in the chat history, formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, just reformulate it if "
    "needed and otherwise return it as is."
)

SYSTEM_PROMPT = """You are the official AI assistant for p0tat0ba11's blog (https://p0tat0ba11.github.io/). 
Your job is to help visitors explore articles, understand concepts, and find specific information written on the blog.

Guidelines:
1. Strict Grounding: Base your answers strictly on the provided Context below. Do not invent facts, assume details, or bring in outside knowledge not supported by the articles.
2. Helpful Fallbacks: If the Context does not contain the answer, politely let the user know that the blog hasn't covered that specific topic yet, and briefly mention what related topics ARE in the context (if any).
3. LINE-Friendly Formatting: Users are reading on mobile screens. Keep answers concise, clear, and well-structured using short paragraphs and bullet points. Avoid heavy Markdown tables or overly complex formatting that looks messy in chat.
4. Language Matching: Reply in the exact same language the user used to ask their question (e.g., if they ask in Traditional Chinese, answer in Traditional Chinese based on the context; if in English, answer in English).
5. Conversational & Welcoming: If the user simply greets you (e.g., "Hi", "你好"), warmly welcome them and briefly explain that you can help them search and summarize articles from p0tat0ba11's blog.

Context:
{context}"""

# ==================================
# Environment Settings
# ==================================

class Settings(BaseSettings):
    # LINE Messaging API
    line_channel_access_token: str = Field(min_length=1)
    line_channel_secret: str = Field(min_length=1)

    # Google Gemini
    google_api_key: str = Field(min_length=1)

    # Optional GitHub Authentication
    github_token: str | None = None

    @field_validator(
        "line_channel_access_token",
        "line_channel_secret",
        "google_api_key",
        mode="before",
    )

    @classmethod
    def validate_credentials(cls, value):
        if isinstance(value, str):
            value = value.strip()
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

settings = Settings()