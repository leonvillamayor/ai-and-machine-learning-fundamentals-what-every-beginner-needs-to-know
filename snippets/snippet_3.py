from pydantic import BaseModel

class FactCheck(BaseModel):
    claim: str
    verdict: str  # "true" | "false" | "uncertain"
    source: str

resp = client.messages.create(
    model="claude-sonnet-4",
    response_model=FactCheck,   # DSPy / instructor style
    messages=[{"role": "user", "content": "Verifica: Tokio es capital de Japón"}],
)