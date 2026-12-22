"""Answer-quality check with real Gemini: GEMINI_API_KEY=... python answers.py [how_many]"""
import json, sys, time
import app, store

def passed(good, total, minimum=0.8):
    return total > 0 and good / total >= minimum


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    items = json.load(open("eval/questions.json"))[:N]
    items += [{"q": q, "expect": None} for q in ("What is the CEO's name?", "What is the share price?")]
    doc = app.index(app.chunk([(1, open("eval/handbook.txt").read())], size=30, overlap=6))
    good = 0
    for item in items:
        answer = "".join(app.generate(item["q"], app.retrieve(doc, item["q"]))).lower()
        if item["expect"]:
            ok = item["expect"].split("the rule is ")[1].rstrip(".").lower() in answer
        else:
            ok = "does not" in answer or "not cover" in answer
        good += ok
        print("PASS" if ok else "FAIL", item["q"])
        time.sleep(5)  # stay inside the free rate limit
    app.store.delete(doc)
    print(f"{good}/{len(items)} correct")
    if not passed(good, len(items)):
        sys.exit("Quality gate failed: under 80% correct")


if __name__ == "__main__":
    main()
