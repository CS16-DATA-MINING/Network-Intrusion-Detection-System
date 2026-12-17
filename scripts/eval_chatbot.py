"""Mesure la part de questions que l'assistant hors-ligne range dans le bon sujet.

Les questions (tests/chatbot_questions.json) ont été écrites avant de regarder les réponses et ne reprennent pas
les exemples de src/chatbot.py. Sortie : reports/metrics/chatbot_eval.json.

Usage : python scripts/eval_chatbot.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.chatbot import offline_answer  # noqa: E402

QUESTIONS = ROOT / "tests" / "chatbot_questions.json"


def evaluate() -> dict:
    rows = []
    for item in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        r = offline_answer(item["q"])
        rows.append({**item, "got": r["intent"], "ok": r["intent"] == item["intent"]})
    wrong = [r for r in rows if not r["ok"]]
    return {"n": len(rows), "accuracy": sum(r["ok"] for r in rows) / len(rows),
            # une question non reconnue propose l'aide ; une mauvaise réponse induit en erreur
            "n_not_understood": sum(r["got"] == "unknown" for r in wrong),
            "n_wrong_topic": sum(r["got"] != "unknown" for r in wrong), "errors": wrong}


if __name__ == "__main__":
    res = evaluate()
    (C.METRICS_DIR / "chatbot_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for e in res["errors"]:
        print(f"  {e['q']}  attendu {e['intent']}, obtenu {e['got']}")
    print(f"Exactitude : {res['accuracy']:.1%} sur {res['n']} questions "
          f"({res['n_not_understood']} non comprises, {res['n_wrong_topic']} mauvais sujet)")
