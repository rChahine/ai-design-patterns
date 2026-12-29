"""Tests hors ligne : un faux LLM rejoue des réponses, aucune clé d'API n'est nécessaire."""

from types import SimpleNamespace

import pytest

from patterns import evaluator_optimizer, orchestrator_workers, prompt_chaining, react, routing
from patterns.evaluator_optimizer import Evaluation
from patterns.llm import LLMError
from patterns.orchestrator_workers import Plan, Subtask
from patterns.prompt_chaining import Outline
from patterns.routing import Category, Route


class FakeLLM:
    """Rejoue les réponses dans l'ordre et enregistre les appels reçus."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []
        self.systems = []

    def ask(self, prompt, system=""):
        self.prompts.append(prompt)
        self.systems.append(system)
        return self.responses.pop(0)

    def ask_structured(self, prompt, schema, system=""):
        response = self.ask(prompt, system)
        assert isinstance(response, schema)
        return response

    def chat(self, messages, system="", tools=None):
        return self.ask(list(messages), system)


# --- Prompt chaining ---


def test_chaining_passes_each_output_to_the_next_step():
    llm = FakeLLM(Outline(title="T", sections=["a", "b", "c"]), "ARTICLE", "TRANSLATION")
    assert prompt_chaining.write_article("sujet", "anglais", llm) == "TRANSLATION"
    assert "- b" in llm.prompts[1]
    assert "ARTICLE" in llm.prompts[2]


def test_chaining_stops_when_the_check_fails():
    llm = FakeLLM(Outline(title="T", sections=["a"]))
    with pytest.raises(prompt_chaining.ChainError):
        prompt_chaining.write_article("sujet", "anglais", llm)
    assert len(llm.prompts) == 1


# --- Routing ---


@pytest.mark.parametrize("category", [Category.BILLING, Category.TECHNICAL, Category.GENERAL])
def test_routing_uses_the_matching_specialist(category):
    specialist = FakeLLM("réponse")
    router = FakeLLM(Route(reasoning="", category=category))
    assert routing.handle("demande", router, specialist) == (category, "réponse")
    assert specialist.systems == [routing.SPECIALISTS[category]]


def test_routing_hands_off_when_unsure():
    specialist = FakeLLM()
    router = FakeLLM(Route(reasoning="", category=Category.UNKNOWN))
    assert routing.handle("?", router, specialist)[1] == routing.HUMAN_HANDOFF
    assert specialist.prompts == []


# --- Orchestrator-workers ---


class EchoWorker:
    def ask(self, prompt, system=""):
        return "fait:" + prompt.rsplit("\n", 1)[-1]


def subtasks(count):
    return Plan(subtasks=[Subtask(title=f"t{i}", instructions=f"i{i}") for i in range(count)])


def test_orchestrator_synthesizes_all_results_in_order():
    orchestrator = FakeLLM(subtasks(3), "SYNTHESIS")
    assert orchestrator_workers.run("tâche", orchestrator, EchoWorker()) == "SYNTHESIS"
    assert "## t0\nfait:i0\n\n## t1\nfait:i1\n\n## t2\nfait:i2" in orchestrator.prompts[1]


def test_orchestrator_caps_the_number_of_subtasks():
    limit = orchestrator_workers.MAX_SUBTASKS
    assert len(orchestrator_workers.plan("tâche", FakeLLM(subtasks(limit + 3)))) == limit


def test_orchestrator_rejects_an_empty_plan():
    with pytest.raises(ValueError):
        orchestrator_workers.plan("tâche", FakeLLM(subtasks(0)))


# --- Evaluator-optimizer ---


def test_evaluator_feedback_reaches_the_next_draft():
    generator = FakeLLM("v1", "v2")
    evaluator = FakeLLM(
        Evaluation(feedback="trop long", approved=False), Evaluation(feedback="", approved=True)
    )
    result = evaluator_optimizer.run("tâche", ["court"], generator, evaluator)
    assert result == evaluator_optimizer.Result("v2", True, 2)
    assert "v1" in generator.prompts[1] and "trop long" in generator.prompts[1]


def test_evaluator_reports_an_exhausted_budget():
    evaluator = FakeLLM(*[Evaluation(feedback="non", approved=False)] * 2)
    result = evaluator_optimizer.run("tâche", [], FakeLLM("v1", "v2"), evaluator, max_iterations=2)
    assert result == evaluator_optimizer.Result("v2", False, 2)


# --- ReAct ---


def tool_call(name, call_id="c1", **arguments):
    block = SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)
    return SimpleNamespace(stop_reason="tool_use", content=[block])


def final(text):
    return SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)]
    )


def test_react_feeds_observations_back_until_the_answer():
    llm = FakeLLM(
        tool_call("get_price", product="clavier"),
        tool_call("calculate", expression="79.90 * 2"),
        final("159,80 EUR"),
    )
    assert react.run("Prix de 2 claviers ?", react.TOOLS, llm) == "159,80 EUR"
    history = llm.prompts[-1]
    assert history[2]["content"][0]["content"] == "79.90 EUR"
    assert history[4]["content"][0]["content"] == "159.8"


@pytest.mark.parametrize(
    "call",
    [
        tool_call("get_price", product="licorne"),
        tool_call("get_price", mauvais="argument"),
        tool_call("inexistant"),
    ],
)
def test_react_turns_tool_errors_into_observations(call):
    llm = FakeLLM(call, final("ok"))
    assert react.run("?", react.TOOLS, llm) == "ok"
    assert llm.prompts[-1][-1]["content"][0]["is_error"] is True


def test_react_stops_after_max_steps():
    llm = FakeLLM(*[tool_call("get_price", product="souris")] * 3)
    with pytest.raises(LLMError):
        react.run("?", react.TOOLS, llm, max_steps=3)


@pytest.mark.parametrize(
    ("expression", "expected"), [("(79.90 * 3 + 249 * 2) * 0.9", "663.93"), ("-2 + 5", "3")]
)
def test_calculate(expression, expected):
    assert react.calculate(expression) == expected


@pytest.mark.parametrize("expression", ["__import__('os')", "9 ** 9", "'a' * 3", "True + 1"])
def test_calculate_rejects_anything_but_arithmetic(expression):
    with pytest.raises(ValueError):
        react.calculate(expression)
