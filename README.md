# AI Design Patterns

Un catalogue de design patterns pour développer des solutions agentiques. Chaque pattern est accompagné d'une implémentation courte en Python, sans framework, pour que le mécanisme reste visible.

## Quel pattern choisir ?

| Pattern | À utiliser quand | Qui décide du chemin ? | Code |
|---|---|---|---|
| [Prompt chaining](#1-prompt-chaining) | Les étapes sont toujours les mêmes | Le code | [`prompt_chaining.py`](patterns/prompt_chaining.py) |
| [Routing](#2-routing) | Les demandes sont de natures différentes | Le LLM choisit une branche définie par le code | [`routing.py`](patterns/routing.py) |
| [Orchestrator-workers](#3-orchestrator-workers) | Les sous-tâches dépendent de la demande | Le LLM choisit les sous-tâches | [`orchestrator_workers.py`](patterns/orchestrator_workers.py) |
| [Evaluator-optimizer](#4-evaluator-optimizer) | La qualité se juge sur des critères clairs | Le LLM décide quand s'arrêter | [`evaluator_optimizer.py`](patterns/evaluator_optimizer.py) |
| [ReAct](#5-react) | Le nombre d'étapes est inconnu | Le LLM, à chaque étape | [`react.py`](patterns/react.py) |

Commencez par le pattern le plus simple qui résout le problème. Plus le LLM a d'autonomie, plus le coût, la latence et la difficulté de débogage augmentent.

## Démarrage

Il faut Python 3.10 ou plus récent.

```bash
git clone https://github.com/rChahine/ai-design-patterns
cd ai-design-patterns
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Les tests fonctionnent hors ligne, sans clé d'API :

```bash
pytest
```

Les exemples appellent l'API Claude, qui est payante :

```bash
export ANTHROPIC_API_KEY="..."
python -m patterns.react
```

La variable `LLM_MODEL` remplace le modèle par défaut. Tout ce qui dépend du fournisseur se trouve dans [`patterns/llm.py`](patterns/llm.py).

## Les patterns

### 1. Prompt chaining

**Problème.** Un seul prompt qui demande trop de choses à la fois donne des résultats irréguliers.

**Solution.** Découper la tâche en étapes fixes. Chaque appel traite la sortie du précédent, et du code vérifie les résultats intermédiaires.

```mermaid
flowchart LR
    A[Sujet] --> B[LLM : plan] --> C{Contrôle}
    C -->|valide| D[LLM : rédaction] --> E[LLM : traduction] --> F[Article]
    C -->|invalide| X[Arrêt]
```

**Dans l'exemple.** Un article est planifié, rédigé puis traduit. Un plan trop court arrête la chaîne avant les étapes suivantes.

**Limites.** Les latences s'additionnent, et une erreur que le contrôle laisse passer se propage jusqu'au bout.

### 2. Routing

**Problème.** Un prompt unique qui couvre tous les cas devient long, et l'améliorer pour un cas en dégrade un autre.

**Solution.** Classer d'abord la demande, puis l'envoyer au prompt ou au modèle spécialisé.

```mermaid
flowchart LR
    A[Demande] --> R{LLM : routeur}
    R -->|billing| B[Facturation]
    R -->|technical| T[Technique]
    R -->|general| G[Général]
    R -->|unknown| H[Humain]
```

**Dans l'exemple.** Un petit modèle classe les demandes d'un support client. Les cas ambigus partent vers un humain au lieu d'être devinés.

**Limites.** Une erreur de classement fausse toute la suite. Mesurez la précision du routeur sur un jeu de demandes réelles.

### 3. Orchestrator-workers

**Problème.** La tâche est trop large pour un seul appel, et son découpage dépend de la demande.

**Solution.** Un orchestrateur définit les sous-tâches, des exécutants les traitent en parallèle, puis l'orchestrateur fusionne les résultats.

```mermaid
flowchart LR
    A[Tâche] --> O[LLM : orchestrateur]
    O --> W1[Exécutant 1] --> S[LLM : synthèse]
    O --> W2[Exécutant 2] --> S
    O --> W3[Exécutant n] --> S
    S --> R[Réponse]
```

**Dans l'exemple.** Une question d'architecture est découpée en cinq angles d'analyse au maximum.

**Limites.** Le coût augmente avec le nombre d'exécutants. Comme ils ne se voient pas, ils peuvent se répéter ou se contredire. Ici, l'échec d'un seul exécutant fait échouer l'ensemble.

### 4. Evaluator-optimizer

**Problème.** Le premier jet est correct, mais ne respecte pas toutes les exigences.

**Solution.** Un LLM produit, un second évalue selon des critères explicites, et sa critique alimente la version suivante.

```mermaid
flowchart LR
    A[Tâche] --> G[LLM : générateur] --> E{LLM : évaluateur}
    E -->|critique| G
    E -->|approuvé| R[Résultat]
    E -->|budget épuisé| N[Résultat non approuvé]
```

**Dans l'exemple.** Une description de produit est réécrite jusqu'à respecter ses critères, en trois itérations au maximum. Le champ `approved` indique si elle a été validée.

**Limites.** Un évaluateur peut être complaisant, surtout s'il utilise le même modèle que le générateur. Si un critère se vérifie par du code, comme un nombre de mots, préférez le code.

### 5. ReAct

**Problème.** On ne peut pas prévoir les étapes : chacune dépend de ce que révèle la précédente.

**Solution.** Donner des outils au LLM et le laisser alterner raisonnement, action et observation jusqu'à la réponse.

```mermaid
flowchart LR
    Q[Question] --> T[LLM : raisonnement]
    T -->|action| O[Outil]
    O -->|observation| T
    T -->|terminé| R[Réponse]
```

**Dans l'exemple.** L'agent chiffre une commande avec un catalogue et une calculatrice. Une erreur d'outil lui est renvoyée comme observation, pour qu'il puisse se corriger.

**Limites.** L'agent peut dériver ou tourner en rond, d'où le plafond `max_steps`. Si un outil a des effets réels (paiement, suppression, envoi), ajoutez une validation humaine avant son exécution.

## Structure

```text
patterns/
  llm.py                    client LLM partagé
  prompt_chaining.py
  routing.py
  orchestrator_workers.py
  evaluator_optimizer.py
  react.py
tests/
  test_patterns.py          tests hors ligne avec un faux LLM
```

## À venir

- Parallelization
- Human-in-the-loop
- Plan-and-execute
- Agentic RAG
- Memory

## Références

- [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), Anthropic : source des patterns 1 à 4
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), Yao et al. : source du pattern 5
