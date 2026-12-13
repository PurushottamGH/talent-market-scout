from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    serpapi_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openrouter_api_key: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    max_pages: int = 3
    batch_size: int = 25


def get_settings() -> Settings:
    return Settings()


_PROVIDER_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "google": "gemini-2.0-flash",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "openai/gpt-4o-mini",
}


def get_llm(settings: Settings | None = None):
    """Return a chat model for the first provider key present, else None.

    None is a valid state: nodes then use deterministic fallbacks over the
    same grounded stats instead of any LLM call.
    """
    settings = settings or get_settings()
    order = ["openai", "anthropic", "google", "groq", "openrouter"]
    if settings.llm_provider:
        provider = settings.llm_provider.lower()
        if provider == "gemini":
            provider = "google"
        order = [provider] + [p for p in order if p != provider]
    keys = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "google": settings.google_api_key or settings.gemini_api_key,
        "groq": settings.groq_api_key,
        "openrouter": settings.openrouter_api_key,
    }
    for provider in order:
        if not keys.get(provider):
            continue
        model = settings.llm_model or _PROVIDER_MODELS[provider]
        try:
            if provider == "openai":
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(api_key=keys[provider], model=model, temperature=0)
            if provider == "anthropic":
                from langchain_anthropic import ChatAnthropic

                return ChatAnthropic(api_key=keys[provider], model=model, temperature=0)
            if provider == "google":
                from langchain_google_genai import ChatGoogleGenerativeAI

                return ChatGoogleGenerativeAI(
                    google_api_key=keys[provider], model=model, temperature=0
                )
            if provider == "groq":
                from langchain_groq import ChatGroq

                return ChatGroq(api_key=keys[provider], model=model, temperature=0)
            if provider == "openrouter":
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(
                    api_key=keys[provider],
                    model=model,
                    temperature=0,
                    base_url="https://openrouter.ai/api/v1",
                )
        except Exception:
            return None
    return None
