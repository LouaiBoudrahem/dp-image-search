"""Évaluation du chatbot : taux de bons appels d'outils sur chatbot_tests.json.

Pour chaque requête, on compare les appels d'outils du LLM aux appels attendus :
- outils corrects : l'ensemble des outils appelés est exactement l'ensemble attendu ;
- arguments corrects : chaque appel attendu a été fait avec les bons arguments
  (noms de races comparés avec la même recherche floue que le serveur MCP) ;
- réponse finale correcte : on exécute nous-mêmes les appels attendus, et la réponse du
  chatbot doit contenir le fait clé de chacun (race, nombre ou nom d'image).

Usage :
    python eval_chatbot.py                       # modèle local par défaut (qwen2.5:7b)
    python eval_chatbot.py --model llama3.1:8b --host http://HOTE_CRIL:11434
    python eval_chatbot.py --tests chatbot_tests_extra.json   # 12 requêtes de contrôle
    python eval_chatbot.py --tests chatbot_tests_v2.json      # 20 requêtes de contrôle (v2)
Résultats : outputs/chatbot_eval_<modele>.csv (ou ..._extra.csv) et un résumé à l'écran.
"""
import argparse
import asyncio
import csv
import json
import re
import unicodedata
from pathlib import Path

from chatbot import DEFAULT_MODEL, SYSTEM_PROMPT, ask, open_session
from mcp_server import classify, count_by, filter_images, find_class, find_similar, most_confused

TOOLS = {"classify": classify, "find_similar": find_similar, "filter_images": filter_images,
         "count_by": count_by, "most_confused": most_confused}
# French names the LLM may use in its answer
ALIASES = {"Persian": ["persan"], "Pug": ["carlin"], "Siamese": ["siamois"], "Abyssinian": ["abyssin"],
           "Saint Bernard": ["saint-bernard"], "Samoyed": ["samoyede"], "Newfoundland": ["terre-neuve"],
           "Pomeranian": ["pomeranien", "loulou"], "Miniature Pinscher": ["pinscher nain"],
           "Russian Blue": ["bleu russe"], "Birman": ["sacre de birmanie", "birmanie"],
           "English Cocker Spaniel": ["cocker anglais"], "Great Pyrenees": ["montagne des pyrenees"]}

BASE = Path(__file__).resolve().parent


def same_image(a, b):
    stem = lambda s: Path(str(s).strip().replace("\\", "/")).stem.lower()
    return stem(a) == stem(b)


def same_label(a, b):
    if not str(a).strip() and not str(b).strip():
        return True
    return find_class(str(a)) is not None and find_class(str(a)) == find_class(str(b))


def same_conf(a, b):
    a = float(a)
    if a > 1:  # le serveur accepte aussi 90 pour 90 %
        a /= 100
    return abs(a - float(b)) < 1e-6


def same_split(a, b):
    norm = lambda s: {"": "all", "trainval": "train"}.get(str(s or "").strip().lower(), str(s).strip().lower())
    return norm(a) == norm(b)


def args_match(expected, got):
    if "split" not in expected and not same_split(got.get("split", "all"), "all"):
        return False  # restricting to the test set changes the answer when the user did not ask for it
    for key, want in expected.items():
        if key not in got:
            return False
        have = got[key]
        try:
            if key == "image" and not same_image(want, have):
                return False
            if key == "label" and not same_label(want, have):
                return False
            if key == "min_confidence" and not same_conf(have, want):
                return False
            if key == "k" and int(have) != int(want):
                return False
            if key == "split" and not same_split(have, want):
                return False
        except (TypeError, ValueError):
            return False
    if not expected and str(got.get("label", "")).strip():  # count_by() sans race
        return False
    return True


def score(expected, calls):
    called = [c["tool"] for c in calls]
    tools_ok = set(called) == {e["tool"] for e in expected}
    args_ok = tools_ok and all(
        any(c["tool"] == e["tool"] and args_match(e["args"], c["args"]) for c in calls)
        for e in expected)
    return tools_ok, args_ok


def plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return text.replace("_", " ")


def key_facts(expected):
    """For each expected call, the values the final answer should mention (any one of them)."""
    facts = []
    for e in expected:
        r = TOOLS[e["tool"]](**e["args"])
        if e["tool"] == "classify":
            facts.append([r["top3"][0]["breed"]])
        elif e["tool"] == "find_similar":
            facts.append([r["similar"][0]["file"]])
        elif e["tool"] == "filter_images":
            facts.append([str(r["count"])] + [x["file"] for x in r["examples"][:1]])
        elif e["tool"] == "count_by":
            facts.append([str(r["predicted_count"])] if "breed" in r else [next(iter(r["predicted_counts"]))])
        elif e["tool"] == "most_confused":
            facts.append([r["most_confused_with"]])
    return facts


def mentions(answer, value):
    text = plain(answer)
    if value.isdigit():
        return re.search(rf"(?<![\d.,]){value}(?![\d]|[.,]\d)", text) is not None
    names = [value] + ALIASES.get(value, [])
    return any(plain(n) in text for n in names)


def answer_correct(expected, answer):
    return all(any(mentions(answer, v) for v in group) for group in key_facts(expected))


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default=None, help="URL Ollama (défaut : local / OLLAMA_HOST)")
    p.add_argument("--tests", default=str(BASE / "chatbot_tests.json"))
    args = p.parse_args()

    tests = json.load(open(args.tests, encoding="utf-8"))
    rows = []
    async with open_session(args.host) as (session, client, tools):
        for i, t in enumerate(tests, 1):
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": t["query"]}]
            try:
                answer, calls = await ask(session, client, args.model, tools, messages, verbose=False)
            except Exception as e:  # erreur réseau / modèle
                answer, calls = f"ERREUR : {e}", []
            tools_ok, args_ok = score(t["expected"], calls)
            answer_ok = answer_correct(t["expected"], answer)
            chain = len(t["expected"]) > 1
            rows.append({"id": i, "query": t["query"], "chain": chain,
                         "expected": json.dumps(t["expected"], ensure_ascii=False),
                         "called": json.dumps([{"tool": c["tool"], "args": c["args"]} for c in calls],
                                              ensure_ascii=False),
                         "tools_ok": tools_ok, "args_ok": args_ok, "answer_ok": answer_ok,
                         "answer": answer.strip()})
            mark = "OK " if args_ok else ("~  " if tools_ok else "KO ")
            print(f"{mark} [{i:2d}] {t['query'][:70]}")
            print(f"       appels : {[(c['tool'], c['args']) for c in calls]}")

    n = len(rows)
    single = [r for r in rows if not r["chain"]]
    chains = [r for r in rows if r["chain"]]
    pct = lambda rs, k: 100 * sum(r[k] for r in rs) / max(1, len(rs))
    summary = [
        f"Modèle : {args.model} | {n} requêtes ({len(single)} à 1 outil, {len(chains)} enchaînées)",
        f"Bons outils             : {pct(rows, 'tools_ok'):.0f} %",
        f"Bons outils + arguments : {pct(rows, 'args_ok'):.0f} %",
        f"  requêtes à 1 outil    : {pct(single, 'args_ok'):.0f} %",
        f"  requêtes enchaînées   : {pct(chains, 'args_ok'):.0f} %",
        f"Réponse finale correcte : {pct(rows, 'answer_ok'):.0f} %",
    ]
    print("\n" + "\n".join(summary))

    out = BASE / "outputs"
    out.mkdir(exist_ok=True)
    tag = args.model.replace(":", "_").replace("/", "_")
    if Path(args.tests).stem != "chatbot_tests":  # e.g. chatbot_tests_extra.json -> ..._extra
        tag += "_" + Path(args.tests).stem.replace("chatbot_tests_", "")
    with open(out / f"chatbot_eval_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"chatbot_eval_{tag}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary) + "\n")
    print(f"\nDétails : outputs/chatbot_eval_{tag}.csv")


if __name__ == "__main__":
    asyncio.run(main())
