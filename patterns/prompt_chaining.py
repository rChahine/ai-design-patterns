"""Prompt chaining : une suite fixe d'appels, chacun traitant la sortie du précédent.

Exemple : sujet -> plan -> [contrôle] -> article -> traduction.
"""

from pydantic import BaseModel

from patterns.llm import LLM

MIN_SECTIONS = 3


class Outline(BaseModel):
    title: str
    sections: list[str]


class ChainError(ValueError):
    """Un contrôle entre deux étapes a échoué."""


def check_outline(outline: Outline) -> None:
    """Contrôle déterministe : on arrête la chaîne avant de payer les étapes suivantes."""
    if len(outline.sections) < MIN_SECTIONS:
        raise ChainError(
            f"Plan trop court : {len(outline.sections)} section(s), minimum {MIN_SECTIONS}"
        )


def write_article(topic: str, language: str, llm: LLM) -> str:
    # Étape 1 : le plan
    outline = llm.ask_structured(
        f"Propose le plan d'un court article sur : {topic}. "
        f"Prévois entre {MIN_SECTIONS} et 5 sections.",
        Outline,
    )
    check_outline(outline)

    # Étape 2 : la rédaction, à partir du plan
    sections = "\n".join(f"- {section}" for section in outline.sections)
    article = llm.ask(
        "Rédige un article en suivant exactement ce plan, "
        "avec un court paragraphe par section.\n\n"
        f"Titre : {outline.title}\n{sections}"
    )

    # Étape 3 : la traduction, à partir de l'article
    return llm.ask(
        f"Traduis cet article en {language}. Réponds uniquement avec la traduction.\n\n{article}"
    )


if __name__ == "__main__":
    print(write_article("les agents IA dans le support client", "anglais", LLM()))
