import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agente import executar
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from datasets import Dataset

GOLDEN_SET = Path(__file__).parent / "golden_set.json"


def calcular_metricas(perguntas: list[dict]) -> dict:
    print(f"Avaliando {len(perguntas)} pergunta(s)...")
    rows = []
    for item in perguntas:
        print(f"  → {item['pergunta'][:60]}...")
        resultado = executar(item["pergunta"])
        rows.append({
            "question": item["pergunta"],
            "answer": resultado["resposta"],
            "contexts": resultado["contexts"] or ["sem contexto"],
            "ground_truth": item.get("resposta_esperada", ""),
        })

    dataset = Dataset.from_list(rows)
    scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
    return scores


def rodar():
    with open(GOLDEN_SET, encoding="utf-8") as f:
        perguntas = json.load(f)

    scores = calcular_metricas(perguntas)
    print("\n=== Resultado RAGAS ===")
    print(scores)


if __name__ == "__main__":
    rodar()