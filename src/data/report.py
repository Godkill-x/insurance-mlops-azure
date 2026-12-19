"""Sob table ek page-e, browser-e dekhar jonno:  python src/data/report.py"""
import json
import webbrowser
from pathlib import Path

import pandas as pd

from look import HISTORY, add_target, read

OUT = HISTORY.parent / "report.html"
TABLES = {
    "claims": ("1 row = 1 ta claim", "policy_no diye policies, garage_id diye garages, claim_id diye investigations"),
    "investigations": ("1 row = 1 ta claim-er todonto, shesh howar por lekha", "claim_id diye claims"),
    "policies": ("1 row = 1 garir 1 bochorer policy", "customer_id diye customers, agent_id diye agents"),
    "customers": ("1 row = 1 jon customer", "customer_id diye policies"),
    "payments": ("1 row = premium-er 1 ta kisti", "policy_no diye policies"),
    "interactions": ("1 row = 1 ta call / email / visit", "customer_id, policy_no"),
    "agents": ("1 row = 1 jon agent", "agent_id diye policies"),
    "garages": ("1 row = 1 ta garage", "garage_id diye claims"),
}
MEANING = dict(line.split("|") for line in """claim_id|Claim-er number
policy_no|Kon policy-r upor claim
accident_date|Durghotona kobe
accident_hour|Koto-tay (0-23)
reported_date|Customer kobe janiyeche. Score ei shomoy lage
claim_type|Nijer garir khoti, onner khoti, na churi
damage_severity|Khoti kotota
claim_amount|Customer koto taka cheyeche
claim_amount_with_gst|Oi taka + GST
garage_id|Kon garage
accident_city|Kon shohor-e
fir_filed|Police-e FIR hoyeche? (1 = ha)
photos_uploaded|Koto ta chobi diyeche
injury_count|Koto jon ahoto
driver_age|Driver-er boyosh
driver_licence_years|Licence koto bochorer
road_type|Kirokom rasta
weather|Abohawa
towing_used|Gari tene nite hoyeche?
claim_currency|Kon mudra
claim_status|Claim-er shesh obostha
approved_amount|Company koto taka monjur koreche
rejection_reason|Keno batil holo
settlement_date|Claim kobe shesh holo
investigation_open_date|Todonto shuru
investigation_close_date|Todonto shesh
investigator_id|Ke todonto koreche
investigation_status|Todonto-r result
investigator_remarks|Todontokari-r montobbo
customer_id|Customer-er number
customer_name|Naam
mobile|Phone number
email|Email
date_of_birth|Jonmo tarikh
gender|Lingo
marital_status|Bibahito kina
occupation|Pesha
annual_income|Bochorer ay
city|Shohor
pincode|Pincode
alternate_address|Ditiyo thikana
country|Desh
kyc_status|Porichoy jachai hoyeche?
customer_since|Kobe theke customer
previous_policy_no|Ager bochorer policy (renew hole)
agent_id|Kon agent bikri koreche
sales_channel|Kibhabe bikri
start_date|Policy shuru
end_date|Policy shesh
policy_term_no|Koto-tomo bochor
product_line|Kon product
vehicle_id|Garir number
vehicle_make|Company
vehicle_model|Model
fuel_type|Jalani
engine_cc|Engine-er maap
vehicle_age|Gari koto bochorer
idv|Garir bima mullo
sum_insured|Garir bima mullo (onno system theke)
annual_premium|Bochorer premium
premium_with_tax|Premium + tax
ncb_percent|Claim na korar chhar (%)
payment_frequency|Bochore koto kisti
addon_zero_dep|Zero depreciation cover
addon_engine_cover|Engine cover
addon_roadside|Rastay sahajjo
voluntary_deductible|Claim-er je ongsho customer nije dey
nominee_declared|Nominee deoa?
policy_status|Policy-r shesh obostha
installment_no|Koto number kisti
due_date|Dewar shesh tarikh
paid_date|Kobe diyeche
amount|Koto taka
payment_mode|Kibhabe diyeche
bounced|Payment fail?
days_late|Koto din deri
contact_date|Kobe jogajog
contact_channel|Kibhabe jogajog
contact_reason|Keno jogajog
duration_min|Koto minute
satisfaction_score|Customer-er rating (1-5)
agent_city|Agent-er shohor
agent_join_date|Kobe jog diyeche
agent_type|Kirokom agent
agent_rating|Agent-er rating
garage_city|Garage-er shohor
is_network_garage|Company-r sathe cashless chukti?
garage_open_year|Kobe khuleche
garage_capacity|Ekshathe koto gari""".splitlines())


def kind(name, s):
    if name in ("mobile", "pincode"):                     # sonkhya diye lekha, kintu jog-biyog kora jay na
        return "ID" if name == "mobile" else "Shreni"
    if name.endswith(("_date", "_since")) or name == "date_of_birth":
        return "Tarikh"
    if s.nunique() > 0.8 * s.notna().sum() and (s.dtype != "float64") or name.endswith(("_id", "_no")) and s.nunique() > 50:
        return "ID"
    return "Sonkhya" if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12 else "Shreni"


def short(v):
    return f"{v / 1e5:.1f}L" if abs(v) >= 1e5 else f"{v / 1e3:.0f}k" if abs(v) >= 1e4 else f"{v:g}"


def fraud_bars(df, s, k):
    """Column-er protita man / bhag-e fraud koto %."""
    if k in ("ID", "Tarikh"):
        return None
    if k == "Sonkhya":
        part = pd.qcut(s, 5, labels=False, duplicates="drop")          # 5 ta soman bhag
        ends = s.groupby(part).agg(["min", "max"])
        names = {i: f"{short(lo)} theke {short(hi)}" for i, lo, hi in ends.itertuples()}
        key, order = part.map(names).astype(object), list(names.values())
    else:
        key = s.astype(object)
        order = list(s.value_counts().index[:10]) if s.dtype != "int64" else sorted(s.unique())
    key = key.where(s.notna(), "(faka)")
    g = df["is_fraud"].groupby(key).agg(["size", "sum", "mean"])
    if s.isna().any():
        order.append("(faka)")
    return [[str(o), int(g.loc[o, "size"]), int(g.loc[o, "sum"]), round(float(g.loc[o, "mean"]) * 100, 1)]
            for o in order if o in g.index]


def describe(name):
    df = read(name)
    if name == "claims":
        df = add_target(df)
    cols = []
    for c in df.columns.drop("is_fraud", errors="ignore"):
        s, k = df[c], kind(c, df[c])
        top = s.value_counts().index[:3] if k == "Shreni" else s.dropna().unique()[:2]
        cols.append({"name": c, "mean": MEANING.get(c, ""), "kind": k, "missing": round(float(s.isna().mean()) * 100, 1),
                     "unique": int(s.nunique()), "eg": ", ".join(str(v)[:30] for v in top),
                     "bars": fraud_bars(df, s, k) if name == "claims" else None})
    return {"name": name, "row": TABLES[name][0], "join": TABLES[name][1], "rows": len(df), "dup": int(df.duplicated().sum()),
            "avg": round(float(df["is_fraud"].mean()) * 100, 1) if name == "claims" else None, "cols": cols}


PAGE = """<!doctype html><html lang="bn-Latn"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Insurance data</title><style>
:root{color-scheme:light;--bg:#f5f5f3;--card:#fff;--ink:#191919;--dim:#666;--line:#e4e4e0;--bar:#257de0;--soft:#e8f1fd;--crit:#dc3c3d;--warn:#fbb315}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111;--card:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#333;--bar:#338ced;--soft:#17283c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 20px 60px}h1{font-size:22px;margin:0 0 14px}
nav{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px}
nav button{font:inherit;padding:7px 14px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
nav button[aria-pressed=true]{border-color:var(--bar);background:var(--soft);font-weight:600}
.about{margin:0 0 14px}.about b{font-size:17px}.dim{color:var(--dim)}
.col{background:var(--card);border:1px solid var(--line);border-radius:10px;margin-bottom:8px}
.head{display:grid;grid-template-columns:minmax(210px,1.5fr) 84px 150px 90px minmax(150px,1.4fr);gap:14px;align-items:center;padding:10px 14px}
summary{list-style:none;cursor:pointer;border-radius:10px}summary::-webkit-details-marker{display:none}summary:hover{background:var(--soft)}
.titles{font-size:13px;color:var(--dim);padding:0 15px 6px}.nm{font-weight:600}.nm small{display:block;font-weight:400;color:var(--dim);font-size:13px}
.eg{font-size:13px;color:var(--dim);overflow-wrap:anywhere}.track{height:8px;border-radius:4px;background:var(--line);overflow:hidden;width:84px;display:inline-block;margin-right:8px}
.track i{display:block;height:100%;background:var(--bar)}.tag{display:inline-flex;align-items:center;gap:6px;font-size:12px;border:1px solid var(--line);border-radius:6px;padding:1px 7px;margin:4px 6px 0 0;font-weight:400}
.tag::before{content:"";width:8px;height:8px;border-radius:2px;background:var(--c)}
.plot{padding:4px 14px 14px}.plot p{margin:0 0 8px;font-size:13px;color:var(--dim)}.area{position:relative}
.b{display:grid;grid-template-columns:150px 1fr;gap:10px;align-items:center;height:26px;border-radius:4px}.b:hover{background:var(--soft)}
.b span:first-child{text-align:right;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lane{display:flex;align-items:center;gap:7px;height:100%;padding-right:56px}.lane i{height:16px;background:var(--bar);border-radius:0 4px 4px 0;min-width:1px}.lane b{font-size:13px;font-weight:600}
.avg{position:absolute;top:0;bottom:0;border-left:1.5px dashed var(--dim);pointer-events:none}
#tip{position:fixed;display:none;background:var(--ink);color:var(--bg);font-size:13px;padding:6px 10px;border-radius:6px;pointer-events:none;z-index:9}
@media(max-width:760px){.titles{display:none}.head{grid-template-columns:1fr 1fr}.b{grid-template-columns:96px 1fr}}
</style><main><h1>Insurance data: kon table-e ki ache</h1><nav></nav><div id="t"></div></main><div id="tip"></div><script>
const D=__DATA__,$=s=>document.querySelector(s),e=s=>String(s).replace(/[&<>"]/g,c=>"&#"+c.charCodeAt(0)+";"),n=x=>x.toLocaleString("en-IN");
const tag=(c,t)=>`<span class="tag" style="--c:var(--${c})">${t}</span>`;
function col(c,t){const f=[];if(c.unique===1&&!c.missing)f.push(tag("crit","Sob row-te ek-i man"));if(c.missing>50)f.push(tag("warn","Beshirbhag faka"));
 const h=`<div class="nm">${e(c.name)}<small>${e(c.mean)}</small>${f.join("")}</div><div>${c.kind}</div><div><span class="track"><i style="width:${c.missing}%"></i></span>${c.missing}%</div><div>${n(c.unique)}</div><div class="eg">${e(c.eg)}</div>`;
 if(!c.bars)return`<div class="col"><div class="head">${h}</div></div>`;
 const m=Math.max(t.avg,...c.bars.map(b=>b[3]));
 return`<details class="col"><summary class="head">${h}</summary><div class="plot"><p>Fraud koto % (dash line = sob claim-er gor, ${t.avg}%)</p><div class="area">${
  c.bars.map(b=>`<div class="b" data-t="${e(b[0])}: ${n(b[1])} claim, ${n(b[2])} fraud (${b[3]}%)"><span>${e(b[0])}</span><span class="lane"><i style="width:${b[3]/m*100}%"></i><b>${b[3]}%</b></span></div>`).join("")
  }<div class="avg" data-a="${t.avg/m}"></div></div></div></details>`}
function place(d){d.querySelectorAll(".avg").forEach(a=>{const l=a.parentNode.querySelector(".lane");if(l)a.style.left=l.offsetLeft+(l.clientWidth-56)*a.dataset.a+"px"})}
function show(i){const t=D[i];document.querySelectorAll("nav button").forEach((b,j)=>b.setAttribute("aria-pressed",i===j));
 $("#t").innerHTML=`<p class="about"><b>${t.name}</b> · ${t.row}<br><span class="dim">${n(t.rows)} row, ${t.cols.length} column${t.dup?`, ${n(t.dup)} ta duplicate row`:""} · Jora: ${t.join}${t.avg?"<br>Column-er upor click korle fraud % dekhabe.":""}</span></p>
 <div class="head titles"><div>Column</div><div>Dhoron</div><div>Faka</div><div>Koto rokom</div><div>Udahoron</div></div>`+t.cols.map(c=>col(c,t)).join("");
 document.querySelectorAll("details").forEach(d=>d.ontoggle=()=>place(d))}
$("nav").innerHTML=D.map((t,i)=>`<button onclick="show(${i})">${t.name}</button>`).join("");show(0);
onresize=()=>document.querySelectorAll("details[open]").forEach(place);
onmousemove=v=>{const b=v.target.closest("[data-t]"),p=$("#tip");p.style.display=b?"block":"none";if(b){p.textContent=b.dataset.t;p.style.left=Math.min(v.clientX+14,innerWidth-p.offsetWidth-8)+"px";p.style.top=v.clientY+16+"px"}};
</script></html>"""

if __name__ == "__main__":
    data = [describe(t) for t in TABLES]
    OUT.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
    print(f"Report: {OUT}")
    webbrowser.open(OUT.as_uri())
