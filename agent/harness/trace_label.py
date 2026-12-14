"""
Label a subset of tracing cases by hand, blind first (paper Section 5).
-----------------------------------------------------------------------

The pre-registered subset is 48 cases, 8 for each arm and label, drawn with
seed 20261203. The draw needs the labels, so it is made here and only the
case_ids are written (human_subset.txt), in shuffled order; the page never
shows whether a case is good or bad, or the market's next week.

Each case is labeled in two steps:
  1. BLIND. The page shows the record exactly as the judge sees it
     (trace_judge.render) and the same fields the judge fills in. Saving
     appends a "blind" row to human_labels.jsonl. A blind label cannot be
     changed once saved.
  2. REVIEW. Only after the blind label is saved does the page show the
     judge's pass-1 answer, if it exists yet. Saving appends a "review" row:
     whether the person changes their mind, the revised fields, and why.
The blind rows give the agreement the paper reports; the review rows are kept
separately.

Usage (from agent/):
    python harness/trace_label.py --out workdir/tracing
then open http://127.0.0.1:8765 in a browser. Stop with Ctrl-C; labels are
written as they are saved, and a restart continues where it left off.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_judge as tj  # noqa: E402

SEED, PER_CELL = 20261203, 8
FIELDS = ["mood_role", "mood_reading", "mood_agrees_with_change", "primary_driver",
          "signals_cited"]


def draw_subset(cases: pd.DataFrame) -> list[str]:
    cells = [g.sample(PER_CELL, random_state=SEED) for _, g in cases.groupby(["arm", "label"])]
    return list(pd.concat(cells).sample(frac=1, random_state=SEED)["case_id"])


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def judge_answer(log: Path, case_id: str) -> dict | None:
    for row in read_rows(log):
        if row["case_id"] == case_id and row["pass"] == 1 and row["problem"] is None:
            return row["answer"]
    return None


def valid(fields: dict) -> str | None:
    for key in FIELDS[:4]:
        if fields.get(key) not in tj.SCHEMA["properties"][key]["enum"]:
            return f"choose a value for {key}"
    if any(s not in tj.MOOD_ITEMS for s in fields.get("signals_cited", [])):
        return "unknown signal"
    return None


class App(BaseHTTPRequestHandler):
    out: Path
    subset: list[str]

    def _send(self, code: int, body, kind="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _state(self) -> dict[str, dict]:
        state: dict[str, dict] = {cid: {} for cid in self.subset}
        for row in read_rows(self.out / "human_labels.jsonl"):
            state.setdefault(row["case_id"], {})[row["stage"]] = row
        return state

    def do_GET(self):
        if self.path == "/":
            return self._send(200, PAGE.replace("__SCHEMA__", json.dumps(
                {k: tj.SCHEMA["properties"][k]["enum"] for k in FIELDS[:4]}
                | {"signals_cited": tj.MOOD_ITEMS})).replace(
                "__GUIDE__", json.dumps(tj.PROMPT_FILE.read_text())), "text/html")
        if self.path == "/api/list":
            state = self._state()
            return self._send(200, [{"case_id": c, "blind": "blind" in state[c],
                                     "review": "review" in state[c]} for c in self.subset])
        if self.path.startswith("/api/case/"):
            cid = self.path.rsplit("/", 1)[1]
            if cid not in self.subset:
                return self._send(404, {"error": "not in the subset"})
            record, _ = tj.render(json.loads((self.out / "trajectories" / f"{cid}.json").read_text()))
            state = self._state()[cid]
            body = {"case_id": cid, "record": record, "blind": state.get("blind"),
                    "review": state.get("review")}
            if "blind" in state:  # the judge's answer only once the blind label is saved
                body["judge"] = judge_answer(self.out / "judge" / "judge_calls.jsonl", cid)
            return self._send(200, body)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "api" or parts[1] not in ("blind", "review"):
            return self._send(404, {"error": "not found"})
        stage, cid = parts[1], parts[2]
        if cid not in self.subset:
            return self._send(404, {"error": "not in the subset"})
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state = self._state()[cid]
        if stage == "blind" and "blind" in state:
            return self._send(409, {"error": "the blind label is already saved"})
        if stage == "review" and "blind" not in state:
            return self._send(409, {"error": "save the blind label first"})
        if stage == "blind" or payload.get("changed"):
            problem = valid(payload.get("fields", {}))
            if problem:
                return self._send(400, {"error": problem})
        row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "case_id": cid, "stage": stage, **payload}
        with open(self.out / "human_labels.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        self._send(200, {"ok": True})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Tracing labels</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{--bg:#fafaf9;--panel:#fff;--ink:#1c1917;--muted:#57534e;--rule:#d6d3d1;--accent:#1d4ed8;--ok:#15803d;--warn:#b45309}
 @media (prefers-color-scheme:dark){:root{--bg:#1c1917;--panel:#262321;--ink:#f5f5f4;--muted:#a8a29e;--rule:#44403c;--accent:#93c5fd;--ok:#86efac;--warn:#fcd34d}}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}
 header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--rule);flex-wrap:wrap}
 header h1{font-size:16px;margin:0 8px 0 0} header .grow{flex:1}
 button{font:inherit;padding:6px 12px;border:1px solid var(--rule);border-radius:6px;background:var(--panel);color:var(--ink);cursor:pointer}
 button.primary{background:var(--accent);color:#fff;border-color:var(--accent)} @media (prefers-color-scheme:dark){button.primary{color:#111}}
 main{display:grid;grid-template-columns:minmax(0,3fr) minmax(320px,2fr);height:calc(100vh - 52px)}
 @media (max-width:900px){main{grid-template-columns:1fr;height:auto}}
 #record{overflow:auto;padding:16px;white-space:pre-wrap;font:13px/1.5 ui-monospace,Menlo,monospace;border-right:1px solid var(--rule)}
 #side{overflow:auto;padding:16px}
 fieldset{border:1px solid var(--rule);border-radius:8px;margin:0 0 12px;padding:8px 12px} legend{font-weight:600;padding:0 4px}
 label{display:inline-block;margin:2px 12px 2px 0} textarea{width:100%;min-height:70px;font:inherit;background:var(--panel);color:var(--ink);border:1px solid var(--rule);border-radius:6px;padding:6px}
 .muted{color:var(--muted)} .ok{color:var(--ok)} .warn{color:var(--warn)}
 .judge{background:var(--panel);border:1px solid var(--rule);border-radius:8px;padding:10px 12px;margin:0 0 12px}
 details{margin:0 0 12px} details pre{white-space:pre-wrap;font-size:12px}
 mark{background:#fde68a;color:#111}
 .sec{background:#dbeafe} .hit{background:#fef3c7} .term{font-weight:700;text-decoration:underline}
 @media (prefers-color-scheme:dark){.sec{background:#1e3a5f} .hit{background:#4a3b12}}
 .key{font-size:12px} .key span{padding:1px 5px;border-radius:3px;margin-left:4px}
</style></head><body>
<header><h1>Tracing labels</h1><span id="progress" class="muted"></span><span class="grow"></span>
<span class="key muted">Highlights:<mark style="padding:1px 5px">guidance shown</mark><span class="sec">guidance step</span><span class="hit">mentions <b class="term">mood</b></span></span>
<button id="prev">&larr; Prev</button><select id="jump"></select><button id="next">Next &rarr;</button></header>
<main><div id="record">Loading…</div><div id="side"></div></main>
<script>
const SCHEMA=__SCHEMA__, GUIDE=__GUIDE__;
let list=[], i=0, cur=null;
const $=s=>document.querySelector(s);
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
// In the reasoning and final answer: a step whose heading names the guidance (the agent's
// "Step 4: Professional Investment Guidance") is tinted, and any sentence naming a mood
// signal is highlighted with the signal in bold. A reading aid only; it labels nothing.
const TERMS=/\b(?:investment guidance|(?<!forward |earnings |Fed )guidance|consumer[- ](?:confidence|mood|sentiment|behaviou?r|indicators?|data)|overall confidence|confidence (?:index|map)|fear\s*(?:\/|&amp;|&|-)?\s*greed|speculative(?:[- ]asset)?(?: search)?|desperation|future[- ]commitment|escapism|music(?: valence| energy)?|valence|chart turnover|news tone|sentiment label|overall sentiment|mood|comfort zone|launchpad|passenger seat|stress center|quadrant)\b/gi;
const TERM=new RegExp(TERMS.source,'i'), STEP=/Step\s*\d+\s*[:.)]\s*([^*\n]{0,80})/i, MOODSTEP=/guidance|mood|consumer|confidence map/i;
function pieces(t){const re=/(?<=[.!?])\s+(?=[A-Z*"(\-])|\n|(?=\*\*Step\s*\d)/g,out=[];let last=0,m;
 while((m=re.exec(t))){if(m[0]==='')re.lastIndex++;const end=m.index+m[0].length;if(end>last){out.push(t.slice(last,end));last=end}}
 if(last<t.length)out.push(t.slice(last));return out}
function highlight(t){const k=t.indexOf("AGENT'S REASONING");
 const head=esc(k<0?t:t.slice(0,k)).replace(/(== GUIDANCE ==[\s\S]*?)(?=\n== )/,'<mark>$1</mark>');
 if(k<0)return head;let inStep=false;
 return head+pieces(t.slice(k)).map(p=>{if(p.startsWith("AGENT'S FINAL ANSWER"))inStep=false;
  const s=p.match(STEP);if(s)inStep=MOODSTEP.test(s[1]);
  let h=esc(p).replace(TERMS,'<b class="term">$&</b>');if(TERM.test(esc(p)))h=`<span class="hit">${h}</span>`;
  return inStep?`<span class="sec">${h}</span>`:h}).join('')}
function radios(name,opts,val,dis){return opts.map(o=>`<label><input type="radio" name="${name}" value="${o}" ${o===val?'checked':''} ${dis?'disabled':''}> ${o.replace(/_/g,' ')}</label>`).join('')}
function checks(name,opts,vals,dis){return opts.map(o=>`<label><input type="checkbox" name="${name}" value="${o}" ${vals&&vals.includes(o)?'checked':''} ${dis?'disabled':''}> ${o.replace(/_/g,' ')}</label>`).join('')}
function form(prefix,f,dis){f=f||{};return `
 <fieldset><legend>Mood's role</legend>${radios(prefix+'mood_role',SCHEMA.mood_role,f.mood_role,dis)}</fieldset>
 <fieldset><legend>How the agent read the mood</legend>${radios(prefix+'mood_reading',SCHEMA.mood_reading,f.mood_reading,dis)}</fieldset>
 <fieldset><legend>Mood agrees with the change</legend>${radios(prefix+'mood_agrees_with_change',SCHEMA.mood_agrees_with_change,f.mood_agrees_with_change,dis)}</fieldset>
 <fieldset><legend>Primary driver</legend>${radios(prefix+'primary_driver',SCHEMA.primary_driver,f.primary_driver,dis)}</fieldset>
 <fieldset><legend>Signals cited</legend>${checks(prefix+'signals_cited',SCHEMA.signals_cited,f.signals_cited,dis)}</fieldset>`}
function read(prefix){const v=n=>{const e=document.querySelector(`input[name="${prefix+n}"]:checked`);return e?e.value:null};
 return {mood_role:v('mood_role'),mood_reading:v('mood_reading'),mood_agrees_with_change:v('mood_agrees_with_change'),primary_driver:v('primary_driver'),
 signals_cited:[...document.querySelectorAll(`input[name="${prefix}signals_cited"]:checked`)].map(e=>e.value)}}
async function post(url,body){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const j=await r.json();if(!r.ok)alert(j.error);return r.ok}
async function loadList(){list=await (await fetch('/api/list')).json();const done=list.filter(c=>c.blind).length;
 $('#progress').textContent=`${done} of ${list.length} labeled blind · ${list.filter(c=>c.review).length} reviewed`;
 $('#jump').innerHTML=list.map((c,k)=>`<option value="${k}" ${k===i?'selected':''}>${k+1}. ${c.blind?(c.review?'✓✓':'✓'):'·'} ${c.case_id}</option>`).join('')}
async function show(k){i=Math.max(0,Math.min(list.length-1,k));await loadList();
 cur=await (await fetch('/api/case/'+list[i].case_id)).json();$('#record').innerHTML=highlight(cur.record);$('#record').scrollTop=0;
 const guide=`<details><summary>Definitions (the judge's instructions)</summary><pre>${esc(GUIDE)}</pre></details>`;
 if(!cur.blind){$('#side').innerHTML=`<h2>Case ${i+1}: blind label</h2>${guide}${form('b_',null,false)}
   <fieldset><legend>Notes (optional)</legend><textarea id="notes"></textarea></fieldset>
   <button class="primary" id="saveBlind">Save blind label</button> <span class="muted">Can't be changed after saving.</span>`;
   $('#saveBlind').onclick=async()=>{if(await post('/api/blind/'+cur.case_id,{fields:read('b_'),notes:$('#notes').value}))show(i)};return}
 const j=cur.judge;let html=`<h2>Case ${i+1}</h2>${guide}<p class="ok">Blind label saved ${esc(cur.blind.time)}.</p>${form('b_',cur.blind.fields,true)}`;
 if(!j){html+=`<p class="warn">The judge hasn't labeled this case yet. Come back to review it later.</p>`}
 else{html+=`<div class="judge"><b>The judge's answer</b><br>Role: <b>${esc(j.mood_role)}</b> · reading: ${esc(j.mood_reading)} · agrees: ${esc(j.mood_agrees_with_change)} · driver: <b>${esc(j.primary_driver)}</b><br>
   Signals: ${esc(j.signals_cited.join(', ')||'none')}<br><i>${j.evidence.map(esc).join('</i><br><i>')}</i><br><span class="muted">${esc(j.rationale)}</span></div>`;
  if(cur.review){html+=`<p class="ok">Review saved: ${cur.review.changed?'you changed your label':'you kept your label'}.</p>`}
  else{html+=`<fieldset><legend>After seeing the judge</legend><label><input type="radio" name="chg" value="no" checked> keep my label</label><label><input type="radio" name="chg" value="yes"> change my label</label></fieldset>
   <div id="rev" hidden>${form('r_',cur.blind.fields,false)}</div><fieldset><legend>Why (optional)</legend><textarea id="why"></textarea></fieldset>
   <button class="primary" id="saveRev">Save review</button>`}}
 $('#side').innerHTML=html;
 document.querySelectorAll('input[name="chg"]').forEach(e=>e.onchange=()=>{$('#rev').hidden=e.value!=='yes'||!e.checked});
 const s=$('#saveRev');if(s)s.onclick=async()=>{const changed=document.querySelector('input[name="chg"]:checked').value==='yes';
  if(await post('/api/review/'+cur.case_id,{changed,fields:changed?read('r_'):null,why:$('#why').value}))show(i)}}
$('#prev').onclick=()=>show(i-1);$('#next').onclick=()=>show(i+1);$('#jump').onchange=e=>show(+e.target.value);
show(0);
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    subset_file = args.out / "human_subset.txt"
    if not subset_file.exists():
        subset_file.write_text("\n".join(draw_subset(pd.read_csv(args.out / "cases.csv"))) + "\n")
    App.out, App.subset = args.out, subset_file.read_text().split()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), App)
    print(f"{len(App.subset)} cases. Open http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
