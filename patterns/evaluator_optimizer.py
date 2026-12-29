"""Evaluator-optimizer : un LLM produit, un autre critique, et l'on boucle.

Exemple : rédiger une description de produit qui respecte des critères précis.
"""

from dataclasses import dataclass

from pydantic import BaseModel

from patterns.llm import LLM


class Evaluation(BaseModel):
    feedback: str  # placé avant le verdict : le modèle critique puis tranche
    approved: bool


@dataclass
class Result:
    content: str
    approved: bool  # False : le budget d'itérations est épuisé
    iterations: int


def generate(task: str, llm: LLM, draft: str = "", feedback: str = "") -> str:
    prompt = f"<tache>\n{task}\n</tache>"
    if draft:
        prompt += (
            f"\n\n<version_precedente>\n{draft}\n</version_precedente>"
            f"\n\n<critique>\n{feedback}\n</critique>"
            "\n\nCorrige la version précédente en tenant compte de la critique."
        )
    return llm.ask(prompt + "\n\nRéponds uniquement avec le texte demandé.")


def evaluate(task: str, criteria: list[str], draft: str, llm: LLM) -> Evaluation:
    checklist = "\n".join(f"- {criterion}" for criterion in criteria)
    return llm.ask_structured(
        "Évalue ce texte. N'approuve que si tous les critères sont remplis ; "
        "sinon, indique précisément quoi corriger.\n\n"
        f"<tache>\n{task}\n</tache>\n\n<criteres>\n{checklist}\n</criteres>\n\n"
        f"<texte>\n{draft}\n</texte>",
        Evaluation,
        system="Tu es un relecteur exigeant. Tu n'es pas l'auteur du texte.",
    )


def run(
    task: str, criteria: list[str], generator: LLM, evaluator: LLM, max_iterations: int = 3
) -> Result:
    if max_iterations < 1:
        raise ValueError("max_iterations doit être au moins égal à 1")

    draft = feedback = ""
    for iteration in range(1, max_iterations + 1):
        draft = generate(task, generator, draft, feedback)
        evaluation = evaluate(task, criteria, draft, evaluator)
        if evaluation.approved:
            return Result(draft, True, iteration)
        feedback = evaluation.feedback
    return Result(draft, False, max_iterations)


if __name__ == "__main__":
    llm = LLM()
    print(
        run(
            task="Écris la description d'une gourde isotherme pour une boutique en ligne.",
            criteria=[
                "Moins de 60 mots",
                "Cite un bénéfice concret pour l'utilisateur",
                "Aucun superlatif",
            ],
            generator=llm,
            evaluator=llm,
        )
    )
