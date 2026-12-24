"""Standalone question classification. No app imports or executor calls."""
import argparse
import concurrent.futures as cf
import getpass
import hashlib
import json
from pathlib import Path
import sys
import time
import requests

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
FILES = ["SKILL.md","references/planning.md","references/workflows.md"]
PROMPT = "\n\n".join((SKILL / name).read_text("utf8") for name in FILES)
DOCS = [
    ("A","AgentAuditor.pdf","F1"), ("B","AgentProcessBench.pdf","F2"),
    ("C","MAS-ProVe.pdf","F2"), ("D","Review.pdf","F1"), ("E","Review.pdf","F2")]
def payload(case):
    ctx = case["context"]
    focus = ["A"] if ctx in ("focus","others") else ["B"] if ctx=="continue" else []
    group = ["B","A","C"] if ctx in ("group","continue","others") else []
    hist = []
    if group:
        hist.append(dict(question="有哪些论文？",answer="1. AgentProcessBench.pdf\n2. AgentAuditor.pdf\n3. MAS-ProVe.pdf"))
    if focus:
        name = dict((k,n) for k,n,_ in DOCS)[focus[0]]
        hist.append(dict(question="总结 "+name,answer="以下为 "+name+" 的总结。"))
    return dict(question=case["question"],history=hist,working_state=dict(focus=focus,group=group),
                catalog=dict(complete=ctx!="partial",folders=[dict(id="F1",name="默认文件夹"),dict(id="F2",name="Agent")],
                             documents=[dict(id=i,filename=n,folder_id=f) for i,n,f in DOCS]))

def call(case, key, model):
    data=payload(case)
    body=dict(model=model,temperature=0,max_tokens=850,response_format={"type":"json_object"},
              messages=[dict(role="system",content=PROMPT),dict(role="user",content=json.dumps(data,ensure_ascii=False))])
    if 'flash' in model:
        body["thinking"]={"type":"disabled"}
    start=time.perf_counter()
    row=dict(id=case["id"],input=data,model=model,prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
    for retry in range(3):
        try:
            r=requests.post("https://api.deepseek.com/chat/completions",headers={"Authorization":"Bearer "+key},
                            json=body,timeout=(12,75),allow_redirects=False)
            if r.status_code==200:
                raw=r.json()
                row.update(output=raw["choices"][0]["message"]["content"],usage=raw.get("usage"),model=raw["model"],
                           seconds=round(time.perf_counter()-start,2))
                return row
            row["error"]="HTTP "+str(r.status_code)
            if r.status_code not in (429,500,502,503,504):
                break
        except requests.RequestException as exc:
            row["error"]=type(exc).__name__
        time.sleep(2**retry)
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",default="deepseek-flash")
    args=parser.parse_args()
    cases=json.loads((HERE/"cases.json").read_text("utf8"))
    print("Test cases:",len(cases),flush=True)
    key=getpass.getpass("DeepSeek key: ").strip()
    if not key: sys.exit("Empty input")
    with args.out.open("x",encoding="utf8") as out:
        def log(row):
            if "output" in row: row.pop("error",None)
            print(row["id"],row.get("error","ok"),flush=True)
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
            out.flush()
        first=call(cases[0],key,args.model)
        log(first)
        if "error" in first: sys.exit(1)
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(lambda c:call(c,key,args.model),cases[1:]):
                log(row)
if __name__=="__main__":
    main()
