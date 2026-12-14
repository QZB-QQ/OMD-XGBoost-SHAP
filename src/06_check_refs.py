"""
06_check_refs.py -- resolve candidate references against Crossref.
Prints the best match, its DOI, year, journal and volume/pages so that the
reference list can be assembled from verified records only.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

QUERIES = [
    "Reverse osmosis desalination: water sources, technology, and today's challenges",
    "The future of seawater desalination: energy, technology, and the environment",
    "Materials for next-generation desalination and water purification membranes",
    "Maximizing the right stuff: the trade-off between membrane permeability and selectivity",
    "Seven chemical separations to change the world",
    "The open membrane database: synthesis-structure-performance relationships of reverse osmosis membranes",
    "Kinetics of film formation by interfacial polycondensation",
    "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure",
    "Leakage in data mining: formulation, detection, and avoidance",
    "Bias in error estimation when using cross-validation for model selection",
    "XGBoost: a scalable tree boosting system",
    "Random forests Breiman machine learning",
    "A unified approach to interpreting model predictions",
    "From local explanations to global understanding with explainable AI for trees",
    "Predicting water and salt permeance of polymeric desalination membranes using interpretable machine learning",
    "Optimizing water-salt separation performance and mechanistic analysis of TFNi nanofiltration membranes via explainable machine learning",
    "Revealing key structural and operating parameters on salt/dye separation of loose nanofiltration membrane by ensemble machine learning",
    "Machine learning for membrane science and technology",
    "Interpretable machine learning for water treatment",
    "Concentration polarization in reverse osmosis desalination",
    "Reverse osmosis membrane performance prediction machine learning SHAP",
    "Uncertainty quantification machine learning materials science",
    "Interfacial polymerization thin film composite polyamide membrane structure property",
    "Salt permeability of polyamide membranes free volume positron annihilation",
    "Nanofiltration membranes review theory technology",
    "Data-driven materials science: a review of challenges and opportunities",
]

out = []
for q in QUERIES:
    url = ("https://api.crossref.org/works?rows=3&select=DOI,title,container-title,volume,"
           "page,issued,author,type&query.bibliographic=" + urllib.parse.quote(q))
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0 (mailto:qzb@example.org)"})
        with urllib.request.urlopen(req, timeout=40) as r:
            items = json.load(r)["message"]["items"]
    except Exception as e:
        print("FAIL", q[:60], e)
        continue
    best = None
    for it in items:
        t = (it.get("title") or [""])[0]
        s = SequenceMatcher(None, t.lower(), q.lower()).ratio()
        if best is None or s > best[0]:
            best = (s, it, t)
    s, it, t = best
    au = it.get("author", [])
    a1 = (au[0].get("family", "") + ", " + au[0].get("given", "")) if au else ""
    rec = {
        "query": q,
        "similarity": round(s, 3),
        "title": t,
        "authors": [f"{a.get('family','')}, {a.get('given','')}" for a in au][:8],
        "journal": (it.get("container-title") or [""])[0],
        "volume": it.get("volume", ""),
        "page": it.get("page", ""),
        "year": (it.get("issued", {}).get("date-parts", [[None]])[0][0]),
        "doi": it.get("DOI", ""),
        "type": it.get("type", ""),
    }
    out.append(rec)
    flag = "OK " if s > 0.80 else "??? "
    print(f"{flag}{s:.2f} {rec['year']} | {t[:78]}")
    print(f"      {rec['journal']} {rec['volume']} {rec['page']}  doi:{rec['doi']}")
    time.sleep(0.4)

json.dump(out, open(r"E:\zhuomianwengjian\SHAP\V2_可投稿\results\ref_candidates.json",
                    "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved -> results/ref_candidates.json")
