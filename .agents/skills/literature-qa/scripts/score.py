"""Offline evaluation of a saved DeepSeek run. Does not call a model or executor."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import re

TITLES=["通用问答","结构化查询","指定范围阅读","内容检索"]
HERE=Path(__file__).resolve().parent
CASES=json.loads((HERE/"cases.json").read_text("utf8"))
def target_of(code):
    return dict(folder_ids=[code[1:]] if code.startswith("@") else [],
                document_ids=[] if code.startswith("@") or code=="*" else code.split(","))

def expect(e):
    t=e["type"]
    x=dict(type=t,status={"?":"clarification_required","!":"document_not_found"}.get(e["target"],"ready"))
    if x["status"]!="ready" or t=="T0":
        return x
    x["target"]=target_of(e["target"])
    p,v=e["param"],e["value"]
    if t=="T1":
        x.update(fields=p.split(","),filters={} if not v else {"year":int(v)} if v.isdigit() else {"filename":v})
    if t=="T2":
        kind,_,value=v.partition(":")
        x.update(action=p,reading_range=dict(type=kind,value=[int(a) for a in value.split(",")] if kind=="page" else value or None))
    if t=="T3":
        x.update(coverage=p)
    return x

def nonempty(s):
    return isinstance(s,str) and bool(s.strip())

def check(c,a):
    e=c["expected"]
    expected=expect(e)
    errors=[]
    for key,value in expected.items():
        got=a.get(key)
        if key=="fields" and isinstance(got,list) and all(isinstance(i,str) for i in got):
            got=sorted(got)
            value=sorted(value)
        if got!=value:
            errors.append(key)
    keys=set(expected)|{"question"}
    if not nonempty(a.get("question")):
        errors.append("question")
    if expected["status"]!="ready":
        keys.add("message")
        if not nonempty(a.get("message")):
            errors.append("message")
    elif e["type"]=="T3":
        keys.add("queries")
        queries=a.get("queries")
        ids=expected["target"]["document_ids"] or [None]
        if not isinstance(queries,list) or len(queries)!=len(ids):
            errors.append("查询数量")
        else:
            for doc,q in zip(ids,queries):
                if not isinstance(q,dict) or set(q)!=({"query","document_id","keywords"}|({"section"} if e["value"] else set())):
                    errors.append("查询字段")
                    continue
                if doc!=q["document_id"]:
                    errors.append("查询目标")
                if e["value"] and q.get("section")!=e["value"]:
                    errors.append("章节范围")
                s=q["query"]
                kw=q["keywords"]
                if not nonempty(s) or len(s)>500 or not re.search("[A-Za-z]",s) or re.search("[一-鿿]",s):
                    errors.append("英文查询")
                if not isinstance(kw,list) or not 1<=len(kw)<=6 or not all(nonempty(w) and re.search("[A-Za-z]",w) for w in kw):
                    errors.append("关键词")
                if not any(k.casefold() in (str(s)+" "+str(kw)).casefold() for k in e["terms"].split(",")):
                    errors.append("术语")
    if set(a)!=keys:
        errors.append("字段集合")
    return list(dict.fromkeys(errors))

def evaluate(path):
    rows=[json.loads(line) for line in path.read_text("utf8").splitlines()]
    assert len(set(r["id"] for r in rows))==len(rows)
    results=[]
    for c in CASES:
        r=next((r for r in rows if r["id"]==c["id"]),{})
        if r and r["input"]["question"]!=c["question"]:
            raise ValueError("Mismatched test case")
        try:
            a=json.loads(r["output"])
            if not isinstance(a,dict):
                raise ValueError
            errors=check(c,a)
        except (KeyError,ValueError):
            a={}
            errors=[r.get("error","JSON 无效或缺失")]
        results.append((c,r,a,errors))
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("--previous",type=Path)
    args=parser.parse_args()
    results=evaluate(args.run)
    previous=evaluate(args.previous)[:len(args.previous.read_text('utf8').splitlines())] if args.previous else []
    stats=Counter()
    for c,r,a,errors in results:
        t=c["expected"]["type"]
        stats[t]+=1
        stats[t+"ok"]+=int(not errors)
        stats[t+"type"]+=int(a.get("type")==t)
        if errors:
            print(c["id"],c["question"],errors,json.dumps(a,ensure_ascii=False))
    print(stats)
    print("Tokens",sum((r.get("usage") or {}).get("total_tokens",0) for c,r,a,e in results))
    write_report(args.run.with_suffix(".html"),results,previous,stats)

def write_report(path,results,previous,stats):
    def show(x):
        return "<pre>"+escape(json.dumps(x,ensure_ascii=False,indent=2))+"</pre>"
    def chips(rows):
        n=len(rows)
        good=sum(not err for c,r,a,err in rows)
        types=sum(a.get("type")==c["expected"]["type"] for c,r,a,err in rows)
        return f"分类 {types}/{n}　·　含参数 {good}/{n}"
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>文献问答 · DeepSeek 分类验证</title>
<style>
*{box-sizing:border-box}body{background:#f1f5f7;color:#173649;font:16px/1.65 "Microsoft YaHei",sans-serif;margin:auto;max-width:1160px;padding:22px}header{padding:26px;background:#12394a;color:white;border-radius:18px}h1,h2,p{margin:8px 0}small{color:#277468}header small{color:#a6efdc}button,input{font:inherit;border:1px solid #c9d5dc;background:white;padding:7px 12px;margin:3px;border-radius:8px}button{cursor:pointer}button.active{color:white;background:#176859}nav{background:#f1f5f7;position:sticky;top:0;padding:10px 0}section,details{padding:15px;border:1px solid #dce4e7;margin:9px 0;background:white;border-radius:12px}details[open]{scroll-margin:110px}summary{cursor:pointer;font-weight:bold}summary span{color:#087562;margin-right:1em}.fail summary span,.fail strong{color:#af401c}.fail{border-color:#d59376}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.55 Consolas,monospace;background:#f5f8f9;padding:12px;border-radius:8px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:6px;border-bottom:1px solid #dde8ec} @media(max-width:700px){.grid{display:block}body{padding:8px}nav{position:static}summary span{display:block}} </style>"""
    html+=f'<header><small>DEEPSEEK FLASH　/　文献问答　·　阶段一</small><h1>问题理解与分类</h1><h2>{chips(results)}</h2>固定模拟目录，逐题独立调用。未接执行器、未调用检索工具。</header>'
    if previous:
        n=len(previous)
        html+=f'<section>初版　{chips(previous)}<br>同题复测　{chips(results[:n])}<br>新增验收题　{chips(results[n:])}</section>'
    html+='<section><table><tr><th>预期类别</th><th>题数</th><th>分类正确</th><th>含参数通过</th></tr>'
    for i,title in enumerate(TITLES):
        t=f"T{i}"
        html+=f'<tr><td>{t}　{title}</td><td>{stats[t]}</td><td>{stats[t+"type"]}</td><td>{stats[t+"ok"]}</td></tr>'
    html+='</table><p>含参数检查类型、状态、目标、字段、动作、范围、覆盖方式、查询数量与基本术语。自由文本不逐字比对。通过不代表检索一定命中。对照集包含提示词中已有的边界示例，不能作为线上准确率。</p></section>'
    html+='<nav><input type="search" placeholder="搜索题目" aria-label="搜索题目"><b></b></nav><main>'
    for i,(c,r,a,err) in enumerate(results):
        t=c['expected']['type']
        prev=previous[i] if i<len(previous) else None
        label="偏差" if err else "通过"
        status=escape(a.get("status","异常"))
        html+=f'<details class="{"fail" if err else "pass"}" data-t="{t}" data-old="{int(bool(prev and prev[3]))}" data-new="{int(not prev)}"><summary><span>{c["id"]:02}　{t}　{label}</span>{escape(c["question"])}</summary>'
        if err:
            html+='<strong>偏差字段　'+escape(', '.join(err))+'</strong>'
        html+=f'<p>状态　{status}　·　耗时 {r.get("seconds","—")} s</p>'
        html+='<div class="grid"><div>预期约束'+show(expect(c["expected"]))
        if c["expected"]["terms"]:
            html+='术语任选其一　'+escape(c["expected"]["terms"])
        if c["expected"]["type"]=="T3" and c["expected"]["value"]:
            html+='<br>章节　'+escape(c["expected"]["value"])
        html+='</div><div>实际输出'+show(a or r.get("output",r.get("error","未返回")))+'</div></div>'
        if prev:
            html+='<details><summary>初版输出　'+escape(", ".join(prev[3]) or "通过")+'</summary>'+show(prev[2])+'</details>'
        html+='<details><summary>本题输入和模拟上下文</summary>'+show(r.get("input",{}))+'</details></details>'
    html+="""</main><script>
const nav=document.querySelector('nav'),items=[...document.querySelectorAll('main>details')],input=document.querySelector('input');let key="全部";
function filter(){let n=0;for(const d of items){const ok=key==="全部"||key===d.dataset.t||key==="偏差"&&d.classList.contains("fail")||key==="初版偏差"&&d.dataset.old==="1"||key==="新增"&&d.dataset.new==="1";d.hidden=!ok||!d.querySelector("summary").textContent.toLowerCase().includes(input.value.toLowerCase());if(!d.hidden)n++}nav.querySelector('b').textContent='　'+n+' 题';nav.querySelectorAll("button").forEach(b=>b.classList.toggle('active',b.textContent===key))}
for(const label of ['全部','T0','T1','T2','T3','偏差','初版偏差','新增']){let b=document.createElement('button');b.textContent=label;b.onclick=()=>{key=label;filter()};nav.insertBefore(b,input)}input.oninput=filter;filter()
</script></html>"""
    path.write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
