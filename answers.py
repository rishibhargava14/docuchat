"""Answer-quality check with real Gemini: GEMINI_API_KEY=... python answers.py [how_many]"""
import json, sys, time
import app, store

def passed(good, total, minimum=0.8):
    return total > 0 and good / total >= minimum


def verdict(answer, judge, answerable):
    """Answerable: a second Gemini call agrees and there is a citation. Otherwise: it must refuse."""
    if not answerable:
        return "does not" in answer.lower() or "not cover" in answer.lower()
    return judge.strip().upper().startswith("YES") and "[" in answer


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    items = json.load(open("eval/questions.json"))[:N]
    items += [{"q": q, "expect": None} for q in ("What is the CEO's name?", "What is the share price?", "Who founded the company?", "What is the office address?")]
    doc = app.index(app.chunk([(1, open("eval/handbook.txt").read())], size=30, overlap=6))
    good = 0
    for item in items:
        answer = "".join(app.generate(item["q"], app.retrieve(doc, item["q"])))
        judge = "NO"
        if item["expect"]:
            time.sleep(5)
            judge = app.gemini([{"text": f"Fact: {item['expect']}\nQuestion: {item['q']}\nAnswer: {answer}\nDoes the answer state the fact correctly? Reply YES or NO."}])
        ok = verdict(answer, judge, bool(item["expect"]))
        good += ok
        print("PASS" if ok else "FAIL", item["q"])
        time.sleep(5)  # stay inside the free rate limit
    app.store.delete(doc)
    print(f"{good}/{len(items)} correct")
    if not passed(good, len(items)):
        sys.exit("Quality gate failed: under 80% correct")


if __name__ == "__main__":
    main()
