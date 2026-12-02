    # Language model for RAG. Leave llm_model empty to disable answering.
    llm_provider: str = "openai_compatible"   # or "anthropic"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout_s: float = 120.0