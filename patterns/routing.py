"""Routing : on classe la demande, puis on l'envoie au traitement spécialisé.

Exemple : un support client avec trois spécialistes et un repli vers un humain.
"""

from enum import Enum

from pydantic import BaseModel

from patterns.llm import LLM

HUMAN_HANDOFF = "Je transmets votre demande à un conseiller."


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    GENERAL = "general"
    UNKNOWN = "unknown"


class Route(BaseModel):
    reasoning: str  # placé avant la catégorie : le modèle justifie puis décide
    category: Category


SPECIALISTS = {
    Category.BILLING: (
        "Tu es spécialiste de la facturation. Ne promets jamais un remboursement : "
        "explique la démarche."
    ),
    Category.TECHNICAL: (
        "Tu es ingénieur support. Propose un diagnostic étape par étape, "
        "en commençant par la cause la plus probable."
    ),
    Category.GENERAL: "Tu es conseiller clientèle. Réponds brièvement et cordialement.",
}


def classify(request: str, llm: LLM) -> Route:
    return llm.ask_structured(
        "Classe cette demande client.\n"
        "- billing : facture, paiement, remboursement\n"
        "- technical : bug, erreur, panne\n"
        "- general : autre question sur le produit ou l'entreprise\n"
        "- unknown : demande ambiguë, hors sujet ou à cheval sur plusieurs catégories\n\n"
        f"<demande>\n{request}\n</demande>",
        Route,
    )


def handle(request: str, router: LLM, specialist: LLM) -> tuple[Category, str]:
    """Renvoie la catégorie retenue et la réponse.

    Le routeur et le spécialiste sont distincts : un petit modèle suffit souvent à classer.
    """
    route = classify(request, router)
    system = SPECIALISTS.get(route.category)
    if system is None:  # dans le doute, on ne devine pas
        return route.category, HUMAN_HANDOFF
    return route.category, specialist.ask(request, system=system)


if __name__ == "__main__":
    router, specialist = LLM(model="claude-haiku-5-5"), LLM()
    for demand in (
        "J'ai été débité deux fois ce mois-ci.",
        "L'application affiche une erreur 500 à la connexion.",
        "Bonjour, c'est au sujet de l'autre fois.",
    ):
        category, answer = handle(demand, router, specialist)
        print(f"[{category.value}] {demand}\n{answer}\n")
