"""Evaluate vector-only vs hybrid retrieval against labelled supporting PDF pages."""
import csv, json
from pathlib import Path
from src.rag import BookAssistant

DATA = Path("evaluation/questions.json")
OUT = Path("evaluation/results.csv")
def main():
    assistant = BookAssistant()
    if not assistant.chunks: raise SystemExit("Build the index first: streamlit run app.py")
    questions = json.loads(DATA.read_text(encoding="utf-8"))
    rows=[]
    for q in questions:
        row={"question":q["question"]}
        for mode in ("vector","improved"):
            hits=assistant.retrieve(q["question"], improved=(mode=="improved"), top_k=5)
            found=any(assistant.chunks[i]["document"]==q["document"] and assistant.chunks[i]["page"]==q["page"] for i,_ in hits)
            row[mode+"_hit"]=int(found)
            row[mode+"_pages"]=";".join(f'{assistant.chunks[i]["document"]}:p{assistant.chunks[i]["page"]}' for i,_ in hits)
        rows.append(row)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    n=len(rows)
    print(f"Questions: {n}")
    for mode in ("vector","improved"):
        hits=sum(r[mode+"_hit"] for r in rows)
        print(f"{mode} top-5 hit rate: {hits}/{n} = {hits/n:.1%}")
    print(f"Detailed results: {OUT}")
if __name__=="__main__": main()
