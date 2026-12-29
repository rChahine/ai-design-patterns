"""Client LLM minimal partagé par tous les patterns.

C'est le seul fichier qui dépend d'un fournisseur. Pour en changer, il suffit de
réécrire cette classe en conservant ses trois méthodes.
"""

import os
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = "claude-sonnet-5-6"
MAX_TOKENS = 16_000

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Le modèle n'a pas produit de réponse exploitable (refus, troncature...)."""


class LLM:
    def __init__(self, model: str | None = None, client: anthropic.Anthropic | None = None):
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.client = client or anthropic.Anthropic()  # lit ANTHROPIC_API_KEY

    def ask(self, prompt: str, system: str = "") -> str:
        """Un prompt en entrée, du texte en sortie."""
        response = self.chat([{"role": "user", "content": prompt}], system=system)
        if response.stop_reason != "end_turn":
            raise LLMError(f"Réponse incomplète : stop_reason={response.stop_reason}")
        return text_of(response)

    def ask_structured(self, prompt: str, schema: type[T], system: str = "") -> T:
        """Un prompt en entrée, un objet Pydantic validé en sortie."""
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            system=system or anthropic.omit,
        )
        if response.parsed_output is None:
            raise LLMError(f"Pas de sortie structurée : stop_reason={response.stop_reason}")
        return response.parsed_output

    def chat(self, messages: list[dict], system: str = "", tools: list[dict] | None = None) -> Any:
        """Appel brut : historique complet et outils. Utilisé par les agents."""
        return self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            messages=messages,
            system=system or anthropic.omit,
            tools=tools or anthropic.omit,
        )


def text_of(response: Any) -> str:
    """Concatène les blocs de texte d'une réponse."""
    return "".join(block.text for block in response.content if block.type == "text")
