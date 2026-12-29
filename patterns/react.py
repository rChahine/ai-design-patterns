"""ReAct : l'agent raisonne, appelle un outil, observe le résultat, et recommence.

Le modèle choisit lui-même le nombre et l'ordre des étapes ; le code ne fixe que les
outils et les garde-fous. Exemple : chiffrer une commande à partir d'un catalogue.
"""

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass

from patterns.llm import LLM, LLMError, text_of

SYSTEM = (
    "Tu réponds en t'appuyant sur les outils. N'invente jamais un prix et ne calcule "
    "jamais de tête. Avant chaque appel d'outil, explique brièvement ton raisonnement."
)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]  # nom -> description ; tous des chaînes obligatoires
    function: Callable[..., str]

    def to_api(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    name: {"type": "string", "description": description}
                    for name, description in self.parameters.items()
                },
                "required": list(self.parameters),
            },
        }


def execute(call, tools: dict[str, Tool]) -> dict:
    """Exécute un appel d'outil. Une erreur devient une observation que l'agent peut corriger."""
    try:
        if call.name not in tools:
            raise ValueError(f"Outil inconnu : {call.name}")
        content, is_error = tools[call.name].function(**call.input), False
    except Exception as error:
        content, is_error = f"{type(error).__name__} : {error}", True
    return {
        "type": "tool_result",
        "tool_use_id": call.id,
        "content": content,
        "is_error": is_error,
    }


def run(question: str, tools: list[Tool], llm: LLM, max_steps: int = 10) -> str:
    registry = {tool.name: tool for tool in tools}
    definitions = [tool.to_api() for tool in tools]
    messages = [{"role": "user", "content": question}]

    for _ in range(max_steps):
        # Raisonnement et action : le modèle décide de la suite
        response = llm.chat(messages, system=SYSTEM, tools=definitions)
        if response.stop_reason == "end_turn":
            return text_of(response)
        if response.stop_reason != "tool_use":
            raise LLMError(f"Arrêt inattendu : stop_reason={response.stop_reason}")

        # Observation : tous les résultats repartent dans un seul message
        messages.append({"role": "assistant", "content": response.content})
        calls = [block for block in response.content if block.type == "tool_use"]
        messages.append({"role": "user", "content": [execute(call, registry) for call in calls]})

    raise LLMError(f"Aucune réponse après {max_steps} étapes")


# --- Outils de l'exemple ---

CATALOG = {"clavier": 79.90, "souris": 34.50, "écran": 249.00}

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}


def get_price(product: str) -> str:
    if product not in CATALOG:
        raise ValueError(f"Produit inconnu. Disponibles : {', '.join(CATALOG)}")
    return f"{CATALOG[product]:.2f} EUR"


def calculate(expression: str) -> str:
    """Évalue + - * / sans eval() : l'expression vient du modèle, donc non fiable."""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("Seuls les nombres et + - * / sont acceptés")

    return str(round(visit(ast.parse(expression, mode="eval").body), 2))


TOOLS = [
    Tool(
        "get_price",
        "Donne le prix unitaire d'un produit du catalogue.",
        {"product": "Nom du produit au singulier, en minuscules"},
        get_price,
    ),
    Tool(
        "calculate",
        "Évalue une expression arithmétique (+ - * / et parenthèses).",
        {"expression": "Par exemple : (79.90 * 3) * 0.9"},
        calculate,
    ),
]

if __name__ == "__main__":
    print(run("Combien coûtent 3 claviers et 2 écrans avec 10 % de remise ?", TOOLS, LLM()))
