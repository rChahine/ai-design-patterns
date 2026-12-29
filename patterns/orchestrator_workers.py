"""Orchestrator-workers : un LLM découpe la tâche, délègue, puis synthétise.

À la différence du chaînage, les sous-tâches ne sont pas connues à l'avance :
c'est l'orchestrateur qui les choisit. Exemple : un rapport d'analyse.
"""

from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from patterns.llm import LLM

MAX_SUBTASKS = 5


class Subtask(BaseModel):
    title: str
    instructions: str


class Plan(BaseModel):
    subtasks: list[Subtask]


def plan(task: str, llm: LLM) -> list[Subtask]:
    result = llm.ask_structured(
        f"Découpe cette tâche en {MAX_SUBTASKS} sous-tâches au maximum. "
        "Elles seront traitées en parallèle par des exécutants qui ne se voient pas : "
        "chacune doit être autonome, sans recouvrement avec les autres.\n\n"
        f"<tache>\n{task}\n</tache>",
        Plan,
    )
    if not result.subtasks:
        raise ValueError("L'orchestrateur n'a produit aucune sous-tâche")
    return result.subtasks[:MAX_SUBTASKS]  # plafond de coût, même si le prompt est ignoré


def work(task: str, subtask: Subtask, llm: LLM) -> str:
    return llm.ask(
        f"Objectif global, pour contexte : {task}\n\n"
        f"Traite uniquement cette partie : {subtask.title}\n{subtask.instructions}"
    )


def run(task: str, orchestrator: LLM, worker: LLM) -> str:
    subtasks = plan(task, orchestrator)

    # map() conserve l'ordre du plan et relance ici l'exception d'un exécutant
    with ThreadPoolExecutor(max_workers=MAX_SUBTASKS) as pool:
        results = list(pool.map(lambda subtask: work(task, subtask, worker), subtasks))

    contributions = "\n\n".join(
        f"## {subtask.title}\n{result}" for subtask, result in zip(subtasks, results)
    )
    return orchestrator.ask(
        "Fusionne ces contributions en une réponse cohérente à la tâche. "
        "Supprime les répétitions et signale les contradictions.\n\n"
        f"<tache>\n{task}\n</tache>\n\n<contributions>\n{contributions}\n</contributions>"
    )


if __name__ == "__main__":
    llm = LLM()
    print(run("Faut-il migrer un monolithe Django vers des microservices ?", llm, llm))
