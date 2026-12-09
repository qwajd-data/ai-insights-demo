"""Core analysis pipeline.

OFFLINE MODE (default, no API key needed) computes everything locally from the uploaded data:
  * sentiment ........ VADER (+ small domain lexicon additions) on every response and sentence
  * themes ........... industry keyword taxonomy (regex themes, mixed membership) + TF-IDF/NMF topic model for anything it misses
  * theme labels ..... top centroid terms, mapped to readable names through a keyword library
  * trends ........... recent-vs-earlier comparisons, by location and over time
  * urgent items ..... regex risk patterns + extreme negativity
  * summary .......... template-driven narrative built from the computed statistics,
                       plus extractive "most representative" sentences (TextRank-style centrality)
  * actions .......... rules driven by the computed themes / trends / urgent items

OPENAI MODE (optional) takes the computed digest (stats + a few quotes) and asks an LLM to write the
executive summary, theme names and actions. The numbers always come from the local pipeline.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.preprocessing import normalize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

MAX_ROWS = 20000

# ----------------------------------------------------------------------------------------------
# Sentiment
# ----------------------------------------------------------------------------------------------
_DOMAIN_LEXICON = {
    "delayed": -1.8, "delay": -1.5, "delays": -1.5, "backorder": -2.0, "leak": -1.8, "leaking": -1.8,
    "leaks": -1.8, "failure": -2.0, "tripped": -1.2, "worn": -1.0, "sticking": -1.2, "crashed": -2.0,
    "mess": -2.0, "unsafe": -2.5, "injured": -2.2, "alarm": -1.2, "threats": -2.5, "threatened": -2.5,
    "arrested": -2.2, "eviction": -2.0, "overtime": -0.8, "understaffed": -1.8, "fatigue": -1.5,
    "reaction": -1.5, "error": -1.8, "retaliation": -2.2, "incomplete": -1.5, "sanctions": -2.0,
    "restraining": -1.5, "packed": -0.8, "freezing": -1.2, "clunky": -1.0, "spill": -2.0,
    "spilled": -2.0, "fire": -1.8, "dizzy": -1.5, "lightheaded": -1.8, "dropped": -1.0,
    "passing": -0.8, "spotless": 2.0, "ahead": 1.0, "pleased": 2.0, "thorough": 1.8,
    "prepared": 1.2, "organized": 1.4, "convenient": 1.8, "painless": 1.8, "backed": -0.8,
    "ignored": -2.0, "brushed": -1.5, "stressed": -1.5, "hidden": -1.0, "confusing": -1.8,
    "chase": -1.0, "nearly": -0.3, "violation": -2.2, "never": -0.8, "nobody": -1.0,
}
_vader = SentimentIntensityAnalyzer()
_vader.lexicon.update(_DOMAIN_LEXICON)


def sentiment(text: str) -> float:
    return _vader.polarity_scores(text)["compound"]


def sentiment_label(x: float) -> str:
    return "Positive" if x >= 0.15 else "Negative" if x <= -0.15 else "Neutral"


# ----------------------------------------------------------------------------------------------
# Industry theme packs (keyword taxonomies). Each theme = a regex over the response text.
# Responses that match no theme are passed to an NMF topic model, so new topics still surface.
# ----------------------------------------------------------------------------------------------
@dataclass
class Group:
    label: str
    pattern: str
    action: str = ""
    timeframe: str = "30 days"
    domain: str = "general"

    def __post_init__(self):
        self.rx = re.compile(self.pattern, re.I)


def _pack(domain, items):
    return [Group(label, pat, act, tf, domain) for label, pat, act, tf in items]


PACK_CLINIC = _pack("clinic", [
    ("Wait times & being seen late", r"\bwait(?:ed|ing|s)?\b(?!\s+(?:for|on)\s+(?:my\s+)?(?:lab|test|result|referral))|\bran late\b|\bnot seen until\b|\bkiosk\b|\bwaiting room\b",
     "Audit check-in and provider schedules at the affected sites; add buffer slots or a floater staffer at peak hours and text patients live delay updates.", "2 weeks"),
    ("Friendly, welcoming staff", r"\b(?:staff|friendly|welcom\w+|warm|kind and helpful)\b",
     "Share these comments with the team and build the behaviours behind them into onboarding.", "30 days"),
    ("Provider listening & care quality", r"\b(?:doctor|dr\.|physician|provider|listened|treatment plan)\b",
     "Recognise the highlighted providers and capture what they do differently as a peer-coaching checklist.", "30 days"),
    ("Billing & insurance confusion", r"\b(?:bill|billing|billed|charged?|copay|insurance|statements?|balance)\b",
     "Review the new statement layout and the quoted-vs-billed workflow; add a one-page 'how to read your bill' and a named billing contact with a call-back SLA.", "2 weeks"),
    ("Phone & scheduling access", r"\b(?:phone|voicemails?|on hold|answers?|transferred|scheduler|same-week|reschedul\w+|returns? (?:phone )?calls|call back)\b|called \d+ times",
     "Add phone coverage or a call-back queue at the affected site, publish same-week slots online and set a 1-business-day voicemail return target.", "2 weeks"),
    ("Patient portal & online tools", r"\b(?:portal|refills?|online check-in|logging me out)\b",
     "Fix portal session time-outs and result downloads; test the online check-in flow with a few real patients.", "30 days"),
    ("Facility, parking & cleanliness", r"\b(?:parking|restrooms?|clean|spotless|modern|exam rooms?|signage|building)\b",
     "Schedule a facilities walk-through at flagged sites (parking overflow, restrooms, signage).", "30 days"),
    ("Telehealth experience", r"\b(?:telehealth|virtual visit|video)\b",
     "Promote telehealth for follow-ups to relieve in-clinic waits; keep the intake flow as is.", "30 days"),
    ("Follow-up & test results", r"\b(?:lab results|test results|referral|follow-up|heard back|chase)\b",
     "Set a result-notification SLA (e.g. 3 business days) and track open referrals and lab callbacks weekly.", "30 days"),
    ("Pediatric care", r"\b(?:kids|children|pediatric|toddler)\b",
     "Highlight pediatric strengths in local marketing and replicate the child-friendly practices elsewhere.", "90 days"),
])

PACK_LAW = _pack("law", [
    ("Personal injury & accident matters", r"\b(?:accident|collision|crash|rear-ended|injur\w+|slip and fall|insurer)\b",
     "Fast-track accident intakes (evidence and medical-bill checklist at first call) to improve conversion.", "30 days"),
    ("Family law: divorce & custody", r"\b(?:divorce|custody|child support|marriage)\b",
     "Prepare a standard custody/divorce intake packet and make sure staffing covers the family-law volume.", "30 days"),
    ("Employment & wage disputes", r"\b(?:employer|laid off|severance|overtime|retaliation|wage|discriminat\w+|demotion)\b",
     "Create an employment intake script and consider targeted outreach while inquiry volume is elevated.", "30 days"),
    ("Immigration matters", r"\b(?:immigration|green card|work authorization|visa)\b",
     "Add an immigration timeline explainer to the website and intake emails.", "90 days"),
    ("Business & contract disputes", r"\b(?:business|llc|landlord|lease|invoices?|contract dispute|vendor)\b",
     "Offer a flat-fee contract review option and a short business-intake form.", "90 days"),
    ("Estate planning & guardianship", r"\b(?:estate|probate|will and trust|guardianship|power of attorney)\b",
     "Package a simple estate-planning offer with fixed fees to convert these inquiries.", "90 days"),
    ("Frustration with prior counsel", r"\b(?:previous|prior) (?:attorney|law firm|firms?|counsel)\b|\bbrushed off\b",
     "Lead with a communication promise (named contact, update cadence) in the first call; these prospects value responsiveness.", "30 days"),
    ("Fees & cost concerns", r"\b(?:fees?|retainer|contingency|payment plans?|cost)\b",
     "Provide a plain-language fee sheet at first contact; offer payment-plan options where the concern is concentrated.", "30 days"),
    ("Slow response / call-back delays", r"\b(?:callback|call back|hear back|slow response|voicemail)\b|competitor",
     "Set a same-business-day response SLA for web forms and voicemails; auto-acknowledge every form and alert when a lead is untouched for 4 hours.", "1 week"),
    ("Time-critical legal deadlines", r"\b(?:served|deadline|hearing|statute of limitations|due in|arrested|eviction|sanctions|restraining order|protective order)\b",
     "Create a same-day escalation path for intakes with deadlines, hearings or safety concerns and confirm an attorney owns each one.", "1 week"),
    ("Positive intake experience & referrals", r"\b(?:intake specialist|same-day consult\w*|at ease|referred by|eager|appreciated how quickly|clear explanation)\b",
     "Keep what works (same-day consults, clear next steps) and ask happy clients for referrals.", "30 days"),
    ("Client documents & preparation", r"\b(?:documents|police report|upload|photos|secure portal)\b",
     "Send a secure upload link and document checklist automatically after intake.", "30 days"),
    ("Conflict checks", r"\bconflicts?\b",
     "Run conflict checks at first contact so they do not delay advice.", "30 days"),
])

PACK_ENERGY = _pack("energy", [
    ("Pump & rotating-equipment failures", r"\b(?:pumps?|bearings?|seal|vibration)\b",
     "Review failure patterns by unit/model and move the worst offenders to condition-based monitoring (vibration/temperature).", "90 days"),
    ("Valve leaks & calibration", r"\b(?:valves?|packing|actuator|positioner)\b",
     "Standardise packing/torque specs and schedule re-tests on repeatedly serviced valves.", "90 days"),
    ("Parts & supplier delays", r"\b(?:parts|backorder|supplier|shipment)\b",
     "Escalate the backordered items with the supplier, qualify an alternate source and pre-stage critical spares at the affected yard.", "2 weeks"),
    ("Site access & permit delays", r"\b(?:site access|gate|permit|hot work|escorts?|shutdown)\b",
     "Agree permit and access windows with customers before mobilising; track crew idle time as a billable-delay metric.", "30 days"),
    ("On-time, on-budget completions", r"\b(?:ahead of schedule|early|on time|under budget|signed off)\b",
     "Document the planning practices behind early finishes and reuse them on other turnarounds.", "30 days"),
    ("Customer praise for crews", r"\b(?:praised|complimented|thanked|teamwork)\b",
     "Share recognition with the crews and use the quotes in proposals.", "30 days"),
    ("Paperwork & documentation burden", r"\bpaperwork\b|job tickets|work order|duplicate entry",
     "Remove duplicate entry between handhelds and paper logs; pre-populate permit/JSA templates.", "30 days"),
    ("Ticketing app / software reliability", r"\b(?:app|handheld|ticketing)\b",
     "Roll back or hot-fix the latest app update, add offline-mode testing and a field feedback channel.", "1 week"),
    ("Safety routines & PPE compliance", r"\b(?:ppe|toolbox|safety meeting|lockout|tagout|gas monitors?)\b|safety check",
     "Keep the pre-job safety routines; share them as a model across all yards.", "30 days"),
    ("Lifting & near-miss safety", r"\bnear[- ]miss\b|\b(?:crane|rigger|sling|spotter|pre-lift)\b",
     "Hold a stand-down on lifting at the affected yard, retrain riggers/spotters, and require a signed lift plan before every crane pick.", "1 week"),
    ("Staffing & fatigue", r"\b(?:understaffed|short a technician|staffing|fatigue|overtime|pulled to another site)\b",
     "Review crew sizing and shift rotation at the flagged yard; cap consecutive overtime and cross-train floaters.", "30 days"),
    ("Preventive maintenance wins", r"\b(?:preventive maintenance|oil analysis)\b",
     "Extend preventive-maintenance programs to additional customers: a good upsell.", "90 days"),
])

PACK_GENERAL = _pack("general", [
    ("Wait times & delays", r"\b(?:wait\w*|slow|delay\w*|late|long time|backorder\w*|took (?:days|weeks|hours))\b",
     "Find where the delay happens (queue, hand-off or supply), set a target turnaround and report it weekly.", "30 days"),
    ("Pricing, billing & charges", r"\b(?:price|pricing|costs?|expensive|bill\w*|charge[ds]?|fees?|refunds?|invoices?)\b",
     "Review how prices and bills are explained; fix the top confusing items and name a billing contact.", "30 days"),
    ("Staff & service quality", r"\b(?:staff|team|employees?|friendly|helpful|rude|professional|courteous|service)\b",
     "Recognise strong performers and coach on the specific behaviours customers mention.", "30 days"),
    ("Communication & responsiveness", r"\b(?:call(?:ed)?|emails?|respon\w+|repl(?:y|ied)|communicat\w+|voicemail|phone|follow[- ]?up|updates?)\b",
     "Set response-time targets and automatic acknowledgements; track follow-ups to closure.", "30 days"),
    ("Quality, defects & problems", r"\b(?:quality|broken|defect\w*|repair\w*|issues?|problems?|failed|failure)\b",
     "Log the recurring problems, find root causes with the owners, and track repeat issues.", "30 days"),
    ("Website, app & online experience", r"\b(?:website|app|portal|online|login|checkout|software)\b",
     "Test the main customer journeys online and fix the top friction points.", "30 days"),
    ("Facility & cleanliness", r"\b(?:clean\w*|dirty|parking|facility|restrooms?|crowded|noisy)\b",
     "Do a walk-through of the affected locations and fix the top facility items.", "30 days"),
    ("Safety & compliance", r"\b(?:safety|unsafe|injur\w+|hazard|incident|compliance|privacy)\b",
     "Review each safety or compliance mention with the responsible lead and close out corrective actions.", "1 week"),
])

PACKS = {"clinic": PACK_CLINIC, "law": PACK_LAW, "energy": PACK_ENERGY, "general": PACK_GENERAL}
PACK_NAMES = {"auto": "Auto-detect", "clinic": "Healthcare clinic", "law": "Law firm / legal", "energy": "Energy & field services", "general": "General business"}
POSITIVE_LABELS = {"Friendly, welcoming staff", "Provider listening & care quality", "Telehealth experience", "Pediatric care",
                   "Positive intake experience & referrals", "On-time, on-budget completions", "Customer praise for crews",
                   "Safety routines & PPE compliance", "Preventive maintenance wins"}

_STOP_EXTRA = {"client", "customer", "told", "said", "just", "really", "got", "would", "also", "one"}

# ----------------------------------------------------------------------------------------------
# Urgent patterns
# ----------------------------------------------------------------------------------------------
URGENT_PATTERNS = [
    # (category, priority, regex)
    ("Safety / medical", "High", r"\b(chest pain|allergic reaction|allergic to|wrong (dose|medication|prescription)|overdose|unconscious|bleeding|fell in|h2s|gas leak|lightheaded|injured (his|her|their|my)\b|sent for medical|small fire|caught fire|evacuat\w*|unsafe|above its rated|over[- ]pressur\w*)"),
    ("Privacy / compliance", "High", r"\b(privacy|hipaa|wrong patient|another patient|records were (emailed|sent)|data breach|formal complaint|filing a complaint|osha|spill\w*|storm drain|discriminat\w+ comment)"),
    ("Legal / time-critical", "High", r"\b(statute of limitations|served with|answer is due|due in \d+ days?|deadline|hearing (is|set)|arrested|protective order|restraining order|eviction|sanctions|jail|tomorrow morning|by (monday|tuesday|wednesday|thursday|friday))\b"),
    ("Threats / harm", "High", r"\b(threat(s|ened|ening)|abus\w+|violen\w+|unsafe at home)\b"),
    ("Churn / escalation risk", "Medium", r"\b(switch(ing)? (clinics|firms|providers|vendors)|signed with a competitor|cancel(l)?(ed|ing)? (my|our)|never (coming|come) back|lawsuit|legal action|report (this|you) to)\b"),
]
_URGENT_RE = [(c, p, re.compile(rx, re.I)) for c, p, rx in URGENT_PATTERNS]


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


_ABBR = re.compile(r"\b(Dr|Mr|Mrs|Ms|St|vs|No|Jr|Sr|Inc|Co)\.\s")


def split_sentences(text: str) -> list:
    text = _ABBR.sub(lambda m: m.group(1) + "~ ", text)
    parts = [s.replace("~ ", ". ").strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
    return parts or [text.strip()]


def clip(s: str, n: int = 240) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def guess_columns(df: pd.DataFrame) -> dict:
    """Best-effort guess of text/date/location/rating columns for an uploaded CSV."""
    out = {"text": None, "date": None, "location": None, "rating": None}
    obj = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    if obj:
        avg_len = {c: df[c].astype(str).str.len().mean() for c in obj}
        out["text"] = max(avg_len, key=avg_len.get)
    for c in df.columns:
        lc = c.lower()
        if out["date"] is None and any(k in lc for k in ("date", "time", "created", "submitted")):
            out["date"] = c
        if out["location"] is None and any(k in lc for k in ("location", "office", "site", "yard", "branch", "clinic", "store")):
            out["location"] = c
        if out["rating"] is None and any(k in lc for k in ("rating", "score", "stars", "nps", "csat")) and pd.api.types.is_numeric_dtype(df[c]):
            out["rating"] = c
    return out


# ----------------------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame, text_col, date_col=None, loc_col=None, rating_col=None) -> pd.DataFrame:
    d = pd.DataFrame({"text": df[text_col].astype(str).str.strip()})
    d["date"] = pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.NaT
    d["location"] = df[loc_col].astype(str).str.strip() if loc_col else "All"
    d["rating"] = pd.to_numeric(df[rating_col], errors="coerce") if rating_col else np.nan
    d["orig_index"] = df.index
    d = d[(d["text"].str.len() >= 3) & (d["text"].str.lower() != "nan")].reset_index(drop=True)
    if len(d) > MAX_ROWS:
        d = d.sample(MAX_ROWS, random_state=0).sort_index().reset_index(drop=True)
    d["sentiment"] = d["text"].map(sentiment)
    d["sent_label"] = d["sentiment"].map(sentiment_label)
    return d


def detect_pack(texts) -> str:
    """Pick the industry pack that covers the most responses (else the general pack)."""
    best, best_cov = "general", 0.0
    for dom in ("clinic", "law", "energy"):
        rxs = [g.rx for g in PACKS[dom]]
        cov = np.mean([any(rx.search(t) for rx in rxs) for t in texts])
        if cov > best_cov:
            best, best_cov = dom, cov
    return best if best_cov >= 0.55 else "general"


def _top_matches(rx, texts, n=5):
    from collections import Counter
    c = Counter()
    for t in texts:
        for m in rx.finditer(t):
            c[m.group(0).lower()] += 1
    return [w for w, _ in c.most_common(n)]


def run_offline(d: pd.DataFrame, n_themes: Optional[int] = None, seed: int = 7, domain: str = "auto") -> dict:
    """Theme discovery.

    1. An industry keyword taxonomy (regex per theme) assigns responses to named themes (mixed membership).
    2. Responses that match no named theme go to a TF-IDF + NMF topic model, so new topics still surface.
    Sentences are used for quotes and for theme-specific sentiment.
    """
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    N = len(d)
    texts = d["text"].tolist()
    pack = detect_pack(texts) if domain == "auto" else domain
    groups = PACKS.get(pack, PACK_GENERAL)

    rows = []
    for i, t in enumerate(texts):
        for sent in split_sentences(t):
            if len(sent.split()) >= 3:
                rows.append((i, sent))
    if not rows:
        rows = [(i, t) for i, t in enumerate(texts)]
    S = pd.DataFrame(rows, columns=["resp", "sentence"])
    if len(S) > 30000:
        S = S.sample(30000, random_state=seed).sort_index().reset_index(drop=True)
    S["sent"] = S["sentence"].map(sentiment)

    themes_raw, labels, tops, grp = [], [], [], []
    covered = np.zeros(N, dtype=bool)
    for g in groups:
        resp = [i for i, t in enumerate(texts) if g.rx.search(t)]
        if len(resp) < max(3, 0.01 * N):
            continue
        rs = set(resp)
        sub = S[S["resp"].isin(rs)]
        hits = sub["sentence"].map(lambda x: len(g.rx.findall(x)))
        sub = sub[hits > 0]
        hits = hits[sub.index]
        ranked = sorted(sub.index, key=lambda ix: (-hits[ix], abs(len(S.at[ix, "sentence"].split()) - 14)))
        sent_mean = float(sub["sent"].mean()) if len(sub) else float(d.loc[resp, "sentiment"].mean())
        themes_raw.append(dict(resp=resp, sent_mean=sent_mean, ranked=ranked))
        labels.append(g.label)
        tops.append(_top_matches(g.rx, [texts[i] for i in resp]))
        grp.append(g)
        covered[resp] = True

    # residual topics
    resid = np.where(~covered)[0]
    if len(resid) >= 20:
        stop = list(ENGLISH_STOP_WORDS | _STOP_EXTRA)
        vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.5,
                              token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-']+\b")
        try:
            Xr = vec.fit_transform([texts[i] for i in resid])
            vocab = np.array(vec.get_feature_names_out())
            k = int(n_themes) if n_themes else int(np.clip(round(np.sqrt(len(resid)) / 2), 2, 5))
            k = max(2, min(k, Xr.shape[1] - 1, len(resid) - 1))
            nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=500)
            Wr = nmf.fit_transform(Xr)
            for c in range(k):
                mem = np.where((Wr[:, c] >= 0.6 * Wr.max(axis=1)) & (Wr[:, c] > 1e-3))[0]
                if len(mem) < max(5, 0.02 * N):
                    continue
                resp = [int(resid[j]) for j in mem]
                words = [vocab[j] for j in np.argsort(-nmf.components_[c])[:6]]
                uni = [w for w in words if " " not in w][:3] or words[:3]
                rs = set(resp)
                sub = S[S["resp"].isin(rs)]
                Xs = vec.transform(sub["sentence"])
                sc = pd.Series(np.asarray(Xs @ nmf.components_[c]).ravel(), index=sub.index)
                ranked = list(sc[sc > 0].sort_values(ascending=False).index)
                themes_raw.append(dict(resp=resp, sent_mean=float(sub["sent"].mean()), ranked=ranked))
                labels.append("Emerging topic: " + ", ".join(uni))
                tops.append(words)
                grp.append(None)
        except ValueError:
            pass

    # extractive centrality over sentences (TextRank-style)
    cv = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
    try:
        Xs_all = cv.fit_transform(S["sentence"])
        sidx = np.random.RandomState(seed).choice(len(S), min(len(S), 3000), replace=False)
        Xc = normalize(Xs_all[sidx])
        central = pd.Series(np.asarray((Xc @ Xc.T).mean(axis=1)).ravel(), index=sidx)
    except ValueError:
        central = pd.Series(dtype=float)
    return dict(S=S, themes_raw=themes_raw, labels=labels, tops=tops, groups=grp, k=len(labels), domain=pack,
                central=central, k_scores={}, coverage=float(covered.mean()))


def build(d: pd.DataFrame, core: dict) -> dict:
    S = core["S"]
    N = len(d)
    has_date = d["date"].notna().any()
    has_loc = d["location"].nunique() > 1
    has_rating = d["rating"].notna().any()
    cutoff = d["date"].quantile(0.7) if has_date else None
    recent = (d["date"] >= cutoff).values if has_date else np.zeros(N, dtype=bool)
    n_recent, n_prior = int(recent.sum()), int((~recent).sum())
    locs = d["location"].values

    themes = []
    for c, raw in enumerate(core["themes_raw"]):
        resp = raw["resp"]
        m = len(resp)
        if m == 0:
            continue
        sent_mean = raw["sent_mean"]
        r_mean = float(d.loc[resp, "rating"].mean()) if has_rating else np.nan
        tone = sent_mean
        if has_rating and not np.isnan(r_mean):
            mid = (d["rating"].min() + d["rating"].max()) / 2
            half = max((d["rating"].max() - d["rating"].min()) / 2, 0.5)
            tone = 0.5 * sent_mean + 0.5 * float(np.clip((r_mean - mid) / half, -1, 1))
        cands, seen = [], set()
        for ix in raw["ranked"]:
            sent_txt = S.at[ix, "sentence"]
            key = re.sub(r"\d+", "#", sent_txt.lower())
            if key in seen:
                continue
            seen.add(key)
            ri = int(S.at[ix, "resp"])
            cands.append(dict(text=clip(sent_txt), location=d.at[ri, "location"],
                              date=(d.at[ri, "date"].strftime("%Y-%m-%d") if pd.notna(d.at[ri, "date"]) else ""),
                              sentiment=float(S.at[ix, "sent"])))
            if len(cands) >= 40:
                break
        quotes, used_loc = [], set()
        for q in cands:                      # prefer quotes from different locations
            if q["location"] not in used_loc:
                quotes.append(q); used_loc.add(q["location"])
            if len(quotes) >= 3:
                break
        for q in cands:
            if len(quotes) >= 3:
                break
            if q not in quotes:
                quotes.append(q)
        rs = np.array(resp)
        if has_date and n_recent and n_prior:
            share_recent = float(recent[rs].sum() / n_recent)
            share_prior = float((~recent[rs]).sum() / n_prior)
        else:
            share_recent = share_prior = m / N
        loc_info = loc_shift = None
        if has_loc:
            best = None
            for loc in d["location"].unique():
                msk = locs == loc
                lm = int(msk[rs].sum())
                share_loc = lm / msk.sum()
                lift = share_loc / (m / N)
                if lm >= 4 and lift >= 1.4 and (best is None or lift * lm > best["lift"] * best["n"]):
                    best = dict(location=loc, n=lm, share=share_loc, lift=lift)
            loc_info = best
            if has_date and n_recent and n_prior:
                bs = None
                for loc in d["location"].unique():
                    msk = locs == loc
                    gr, gp = int((msk & recent).sum()), int((msk & ~recent).sum())
                    if gr < 8 or gp < 8:
                        continue
                    rr = int((msk[rs] & recent[rs]).sum())
                    pp = int((msk[rs] & ~recent[rs]).sum())
                    a_, b_ = rr / gr, pp / gp
                    if rr >= 4 and (bs is None or (a_ - b_) > (bs["recent"] - bs["prior"])):
                        bs = dict(location=loc, recent=a_, prior=b_, recent_n=rr)
                loc_shift = bs
        themes.append(dict(
            id=c, label=core["labels"][c], top_terms=core["tops"][c], group=core["groups"][c], resp=resp,
            mentions=m, share=m / N, sentiment=sent_mean, tone=tone, avg_rating=r_mean,
            share_recent=share_recent, share_prior=share_prior, delta=share_recent - share_prior,
            location=loc_info, loc_shift=loc_shift, quotes=quotes, description="",
            kind=("Positive" if (tone >= 0.25 or (core["labels"][c] in POSITIVE_LABELS and tone >= 0.1)) else "Negative" if tone <= -0.05 else "Neutral/Operational"),
        ))
    themes.sort(key=lambda t: -t["mentions"])
    id_map = {t["id"]: i for i, t in enumerate(themes)}
    resp_theme = {i: [] for i in range(N)}
    for t in themes:
        for r in t["resp"]:
            resp_theme[r].append(id_map[t["id"]])
    for t in themes:
        t["id"] = id_map[t["id"]]
        del t["resp"]
    d["themes"] = [resp_theme[i] for i in range(N)]
    return dict(themes=themes, recent_cutoff=cutoff)


def sentiment_views(d: pd.DataFrame, themes: list) -> dict:
    out = {}
    has_date = d["date"].notna().any()
    if has_date:
        dd = d[d["date"].notna()].copy()
        span = (dd["date"].max() - dd["date"].min()).days
        if span <= 120:
            dd["period"] = dd["date"].dt.to_period("W").dt.start_time
        else:
            dd["period"] = dd["date"].dt.to_period("M").dt.start_time
        t = dd.groupby("period").agg(sentiment=("sentiment", "mean"), responses=("sentiment", "size"),
                                      rating=("rating", "mean")).reset_index()
        t["rolling"] = t["sentiment"].rolling(3, min_periods=1, center=True).mean()
        out["time"] = t
        dd["month"] = dd["date"].dt.to_period("M").dt.start_time
        lt = dd.groupby(["month", "location"]).agg(sentiment=("sentiment", "mean"), responses=("sentiment", "size")).reset_index()
        out["loc_time"] = lt
        mix = dd.groupby(["month", "sent_label"]).size().unstack(fill_value=0)
        for c in ("Positive", "Neutral", "Negative"):
            if c not in mix:
                mix[c] = 0
        out["mix"] = (mix[["Positive", "Neutral", "Negative"]].div(mix.sum(axis=1), axis=0)).reset_index()
    loc = d.groupby("location").agg(sentiment=("sentiment", "mean"), responses=("sentiment", "size"),
                                    rating=("rating", "mean"),
                                    negative_share=("sent_label", lambda s: (s == "Negative").mean())).reset_index()
    out["loc"] = loc.sort_values("sentiment")
    # monthly share of responses mentioning each of the top themes
    if has_date and themes:
        dd = d[d["date"].notna()]
        months = dd["date"].dt.to_period("M").dt.start_time
        rows = []
        for t in themes[:8]:
            has = dd["themes"].map(lambda x: t["id"] in x)
            sh = has.groupby(months).mean()
            rows += [(t["label"], m_, v) for m_, v in sh.items()]
        out["theme_time"] = pd.DataFrame(rows, columns=["theme", "month", "share"])
    # theme x location heatmap of share of responses mentioning
    if d["location"].nunique() > 1 and themes:
        rows = []
        for t in themes:
            for locn, g in d.groupby("location"):
                m = sum(1 for th in g["themes"] if t["id"] in th)
                rows.append((t["label"], locn, m / len(g)))
        out["heat"] = pd.DataFrame(rows, columns=["theme", "location", "share"]).pivot(index="theme", columns="location", values="share")
    return out


def find_urgent(d: pd.DataFrame) -> list:
    items = []
    for i, row in d.iterrows():
        hits = []
        snippet = None
        for cat, pr, rx in _URGENT_RE:
            m = rx.search(row["text"])
            if m:
                hits.append((cat, pr, m.group(0)))
                if snippet is None or pr == "High":
                    snippet = next((x for x in split_sentences(row["text"]) if rx.search(x)), None)
        reason = None
        if hits:
            hits.sort(key=lambda h: 0 if h[1] == "High" else 1)
            cat, pr, kw = hits[0]
            reason = f"“{kw.strip()}”"
        elif row["sentiment"] <= -0.85 and (np.isnan(row["rating"]) or row["rating"] <= 2):
            cat, pr, reason = "Extreme negativity", "Medium", f"sentiment {row['sentiment']:+.2f}"
        else:
            continue
        items.append(dict(index=int(i), orig_index=int(row["orig_index"]), priority=pr, category=cat, trigger=reason,
                          date=(row["date"].strftime("%Y-%m-%d") if pd.notna(row["date"]) else ""),
                          location=row["location"], rating=(None if np.isnan(row["rating"]) else float(row["rating"])),
                          sentiment=float(row["sentiment"]), text=clip(snippet or row["text"], 420),
                          full_text=clip(row["text"], 700)))
    items.sort(key=lambda x: (0 if x["priority"] == "High" else 1, x["sentiment"]))
    return items


def make_insights(d, themes, views, urgent) -> list:
    """Data-driven findings (facts with numbers). Used by the summary and the actions."""
    ins = []
    # sentiment drift
    if d["date"].notna().any():
        cutoff = d["date"].quantile(0.7)
        r, p = d[d["date"] >= cutoff], d[d["date"] < cutoff]
        if len(r) >= 10 and len(p) >= 10:
            diff = r["sentiment"].mean() - p["sentiment"].mean()
            ins.append(dict(kind="overall_drift", diff=float(diff), recent=float(r["sentiment"].mean()), prior=float(p["sentiment"].mean())))
            if d["location"].nunique() > 1:
                for loc, g in d.groupby("location"):
                    gr, gp = g[g["date"] >= cutoff], g[g["date"] < cutoff]
                    if len(gr) >= 8 and len(gp) >= 8:
                        ins.append(dict(kind="loc_drift", location=loc, diff=float(gr["sentiment"].mean() - gp["sentiment"].mean()),
                                        recent=float(gr["sentiment"].mean()), prior=float(gp["sentiment"].mean())))
    for t in themes:
        if t["mentions"] < 8:
            continue
        ls = t["loc_shift"]
        loc_rise = ls is not None and (ls["recent"] - ls["prior"]) >= 0.12
        if t["delta"] >= 0.04 or loc_rise:
            ins.append(dict(kind="rising_theme", theme=t["id"], label=t["label"], prior=t["share_prior"], recent=t["share_recent"],
                            loc=ls if loc_rise else None, loc_diff=(ls["recent"] - ls["prior"]) if ls else 0.0,
                            overall=t["delta"] >= 0.04, negative=t["tone"] < 0.1 and t["kind"] != "Positive"))
        if t["delta"] <= -0.04:
            ins.append(dict(kind="falling_theme", theme=t["id"], label=t["label"], prior=t["share_prior"], recent=t["share_recent"]))
    return ins


def compose_summary(meta, d, themes, views, urgent, insights) -> list:
    paras = []
    N = meta["n"]
    avg = d["sentiment"].mean()
    posr, negr = (d["sent_label"] == "Positive").mean(), (d["sent_label"] == "Negative").mean()
    span = f" between {meta['date_min']} and {meta['date_max']}" if meta["date_min"] else ""
    locs = f" across {meta['n_locations']} locations" if meta["n_locations"] > 1 else ""
    rating = f" and an average rating of {d['rating'].mean():.2f}" if d["rating"].notna().any() else ""
    tone = sentiment_label(avg).lower()
    paras.append(f"We analysed **{N:,} responses**{span}{locs}. Overall tone is **{tone}** (average sentiment {avg:+.2f}{rating}): "
                 f"{pct(posr)} of responses read positive and {pct(negr)} negative.")
    neg = sorted([t for t in themes if t["kind"] == "Negative"], key=lambda t: -(t["mentions"] * max(0.05, -t["tone"])))
    pos = sorted([t for t in themes if t["kind"] == "Positive"], key=lambda t: -t["mentions"])
    top = themes[:3]
    s = "The most discussed topics were " + "; ".join(f"**{t['label']}** ({t['mentions']} responses, {pct(t['share'])})" for t in top) + "."
    paras.append(s)
    bits = []
    if neg:
        bits.append("The biggest pain points are " + ", ".join(f"**{t['label']}** ({t['mentions']} mentions, tone {t['tone']:+.2f})" for t in neg[:3]) + ".")
    if pos:
        bits.append("Strongest positives: " + ", ".join(f"**{t['label']}** ({t['mentions']})" for t in pos[:2]) + ".")
    if bits:
        paras.append(" ".join(bits))
    # trends
    tb = []
    od = next((i for i in insights if i["kind"] == "overall_drift"), None)
    if od and abs(od["diff"]) >= 0.05:
        tb.append(f"Sentiment in the most recent period is {'up' if od['diff'] > 0 else 'down'} {abs(od['diff']):.2f} points versus the earlier period "
                  f"({od['prior']:+.2f} → {od['recent']:+.2f}).")
    ld = sorted([i for i in insights if i["kind"] == "loc_drift"], key=lambda i: i["diff"])
    if ld and ld[0]["diff"] <= -0.1:
        tb.append(f"**{ld[0]['location']}** shows the sharpest decline ({ld[0]['prior']:+.2f} → {ld[0]['recent']:+.2f}).")
    for r in sorted([i for i in insights if i["kind"] == "rising_theme" and i["negative"]], key=lambda i: -max(i["recent"] - i["prior"], i["loc_diff"]))[:3]:
        if r["loc"]:
            tb.append(f"**{r['label']}** is rising at **{r['loc']['location']}**: {pct(r['loc']['prior'])} → {pct(r['loc']['recent'])} of its responses in the recent period"
                      + (f" (overall {pct(r['prior'])} → {pct(r['recent'])})." if r["overall"] else "."))
        else:
            tb.append(f"**{r['label']}** is rising: {pct(r['prior'])} → {pct(r['recent'])} of responses.")
    if d["location"].nunique() > 1:
        lv = views["loc"]
        w, b = lv.iloc[0], lv.iloc[-1]
        tb.append(f"By location, **{b['location']}** has the most positive feedback ({b['sentiment']:+.2f}) and **{w['location']}** the least ({w['sentiment']:+.2f}).")
    if tb:
        paras.append(" ".join(tb))
    hi = [u for u in urgent if u["priority"] == "High"]
    me = [u for u in urgent if u["priority"] != "High"]
    if urgent:
        cats = pd.Series([u["category"] for u in hi]).value_counts()
        cs = ", ".join(f"{v} {k.lower()}" for k, v in cats.items())
        paras.append(f"**{len(hi)} high-priority item(s)** need prompt human follow-up" + (f" ({cs})" if cs else "") +
                     f", and {len(me)} more are flagged for watch. The exact comments are listed in the urgent items section.")
    return paras


def compose_actions(themes, insights, urgent, d) -> list:
    acts = []
    hi = [u for u in urgent if u["priority"] == "High"]
    if hi:
        cats = sorted({u["category"].lower() for u in hi})
        acts.append(dict(priority="High", timeframe="Today", title=f"Triage the {len(hi)} high-priority flagged comments",
                         rationale=f"They mention {', '.join(cats)}. Assign an owner to each, contact the person where possible and log the outcome."))
    used = set()
    for r in sorted([i for i in insights if i["kind"] == "rising_theme" and i["negative"]], key=lambda i: -max(i["recent"] - i["prior"], i["loc_diff"]))[:3]:
        t = next(x for x in themes if x["id"] == r["theme"])
        g = t["group"]
        if r["loc"]:
            what = f"At {r['loc']['location']}, mentions grew from {pct(r['loc']['prior'])} to {pct(r['loc']['recent'])} of responses."
            title = f"Contain the rising issue at {r['loc']['location']}: {t['label']}"
        else:
            what = f"Mentions grew from {pct(r['prior'])} to {pct(r['recent'])} of responses."
            title = f"Contain the rising issue: {t['label']}"
        acts.append(dict(priority="High", timeframe=(g.timeframe if g else "2 weeks"), title=title,
                         rationale=what + " " + (g.action if g and g.action else "Investigate the root cause with the site lead and set a weekly check on this metric.")))
        used.add(t["id"])
    neg = sorted([t for t in themes if t["kind"] == "Negative" and t["id"] not in used], key=lambda t: -(t["mentions"] * max(0.05, -t["tone"])))
    for t in neg[:3]:
        g = t["group"]
        where = f" Concentrated at {t['location']['location']} ({t['location']['n']} mentions, {t['location']['lift']:.1f}x the average)." if t["location"] else ""
        acts.append(dict(priority="Medium", timeframe=(g.timeframe if g else "30 days"), title=f"Fix: {t['label']}",
                         rationale=f"{t['mentions']} responses ({pct(t['share'])}), tone {t['tone']:+.2f}.{where} " +
                                   (g.action if g and g.action else f"Review the {t['mentions']} comments, assign an owner and aim to cut mentions by 25% next quarter.")))
    for t in [t for t in themes if t["kind"] == "Positive"][:2]:
        g = t["group"]
        acts.append(dict(priority="Low", timeframe="30-90 days", title=f"Amplify: {t['label']}",
                         rationale=f"{t['mentions']} responses ({pct(t['share'])}) are positive. " + (g.action if g and g.action else "Recognise the team and replicate the practice elsewhere.")))
    lv = d.groupby("location")["sentiment"].mean().sort_values()
    if len(lv) > 1 and lv.iloc[0] < d["sentiment"].mean() - 0.08:
        acts.append(dict(priority="Medium", timeframe="30 days", title=f"Run a site review at {lv.index[0]}",
                         rationale=f"Lowest average sentiment ({lv.iloc[0]:+.2f} vs {d['sentiment'].mean():+.2f} overall). Compare its processes with {lv.index[-1]} ({lv.iloc[-1]:+.2f})."))
    return acts


def analyze(df: pd.DataFrame, text_col: str, date_col=None, loc_col=None, rating_col=None,
            n_themes: Optional[int] = None, domain: str = 'auto') -> dict:
    t0 = time.time()
    d = prepare(df, text_col, date_col, loc_col, rating_col)
    if len(d) < 8:
        raise ValueError("Need at least 8 non-empty text rows to analyse.")
    core = run_offline(d, n_themes, domain=domain)
    b = build(d, core)
    themes = b["themes"]
    views = sentiment_views(d, themes)
    urgent = find_urgent(d)
    insights = make_insights(d, themes, views, urgent)
    meta = dict(
        n=len(d), n_locations=int(d["location"].nunique()),
        date_min=(d["date"].min().strftime("%b %d, %Y") if d["date"].notna().any() else ""),
        date_max=(d["date"].max().strftime("%b %d, %Y") if d["date"].notna().any() else ""),
        avg_sentiment=float(d["sentiment"].mean()),
        avg_rating=(float(d["rating"].mean()) if d["rating"].notna().any() else None),
        pct_negative=float((d["sent_label"] == "Negative").mean()),
        n_urgent_high=sum(1 for u in urgent if u["priority"] == "High"),
        n_urgent_watch=sum(1 for u in urgent if u["priority"] != "High"),
        k=len(themes), k_scores=core["k_scores"], mode="offline", model=None,
        method="Offline mode: industry keyword themes + NMF topics for the rest, VADER sentiment, rule-based urgency flags, extractive summary",
    )
    # most representative sentences (extractive)
    cen = core["central"].sort_values(ascending=False)
    rep, seen_c, seen_t = [], set(), set()
    for ix in cen.index:
        s = core["S"].at[ix, "sentence"]
        c = int(core["S"].at[ix, "resp"]) % 7
        if s.lower() in seen_t or len(s.split()) < 6:
            continue
        seen_t.add(s.lower())
        seen_c.add(c)
        rep.append(clip(s))
        if len(rep) >= 3:
            break
    result = dict(df=d, themes=themes, views=views, urgent=urgent, insights=insights, meta=meta, representative=rep)
    result["summary"] = compose_summary(meta, d, themes, views, urgent, insights)
    result["actions"] = compose_actions(themes, insights, urgent, d)
    meta["runtime_s"] = round(time.time() - t0, 2)
    return result


# ----------------------------------------------------------------------------------------------
# Time-saved estimate
# ----------------------------------------------------------------------------------------------
@dataclass
class TimeAssumptions:
    sec_per_response: float = 45.0      # read + tag + note-taking for one free-text response
    writeup_hours: float = 3.0          # charts, summary writing, formatting the deck/report
    hourly_rate: float = 60.0           # loaded cost of the analyst's time


def time_saved(n: int, runtime_s: float, a: TimeAssumptions) -> dict:
    manual_h = n * a.sec_per_response / 3600 + a.writeup_hours
    auto_h = runtime_s / 3600 + 0.1  # + ~6 min human review of the output
    saved = max(0.0, manual_h - auto_h)
    return dict(manual_hours=manual_h, auto_hours=auto_h, saved_hours=saved, saved_dollars=saved * a.hourly_rate,
                pct=saved / manual_h if manual_h else 0)


# ----------------------------------------------------------------------------------------------
# Optional OpenAI mode
# ----------------------------------------------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"\(?\b\d{3}\)?[-. ]?\d{3}[-. ]\d{4}\b")


def redact(s: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", s))


def build_digest(result: dict, max_quotes: int = 3, max_urgent: int = 10) -> dict:
    m = result["meta"]
    return dict(
        stats=dict(responses=m["n"], locations=m["n_locations"], period=f"{m['date_min']} to {m['date_max']}",
                   avg_sentiment=round(m["avg_sentiment"], 3), avg_rating=m["avg_rating"], pct_negative=round(m["pct_negative"], 3)),
        themes=[dict(id=t["id"], current_label=t["label"], top_terms=t["top_terms"], mentions=t["mentions"], share=round(t["share"], 3),
                     tone=round(t["tone"], 3), share_prior=round(t["share_prior"], 3), share_recent=round(t["share_recent"], 3),
                     concentrated_at=(t["location"]["location"] if t["location"] else None),
                     quotes=[redact(q["text"]) for q in t["quotes"][:max_quotes]]) for t in result["themes"]],
        location_sentiment={r["location"]: round(r["sentiment"], 3) for _, r in result["views"]["loc"].iterrows()},
        urgent=[dict(priority=u["priority"], category=u["category"], location=u["location"], date=u["date"], text=redact(u["text"][:300]))
                for u in result["urgent"][:max_urgent]],
        findings=[{k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in i.items() if k != "loc"} for i in result["insights"]],
    )


_SYSTEM = ("You are a senior business analyst writing for a small-business owner. You receive a JSON digest computed locally from "
           "customer/field text data (all numbers are already computed). Write ONLY from the digest; never invent numbers, names or facts. "
           "Return a JSON object with keys: executive_summary (string, 3 short paragraphs, markdown allowed, no headings), "
           "theme_labels (object mapping theme id as string to {label: <=5 words, description: one sentence}), "
           "actions (array of 4-7 objects {priority: High|Medium|Low, timeframe, title, rationale} - concrete, specific, ordered by priority).")


def llm_enhance(result: dict, model: str, api_key: str, client=None) -> dict:
    """Return a copy of `result` with LLM-written summary / labels / actions. Raises on failure."""
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, timeout=60)
    digest = build_digest(result)
    resp = client.chat.completions.create(
        model=model, temperature=0.2, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": json.dumps(digest, default=str)}])
    data = json.loads(resp.choices[0].message.content)
    out = dict(result)
    out["themes"] = [dict(t) for t in result["themes"]]
    out["meta"] = dict(result["meta"], mode="openai", model=model,
                       method=f"AI mode ({model}): statistics, clustering and urgency flags computed locally; narrative, theme names and actions written by the LLM from an excerpted digest")
    summ = data.get("executive_summary")
    if isinstance(summ, str) and summ.strip():
        out["summary"] = [p.strip() for p in summ.split("\n\n") if p.strip()]
    for k, v in (data.get("theme_labels") or {}).items():
        try:
            t = out["themes"][int(k)]
        except (ValueError, IndexError):
            continue
        if isinstance(v, dict):
            t["label"] = str(v.get("label") or t["label"])[:60]
            t["description"] = str(v.get("description") or "")
    acts = []
    for a in data.get("actions") or []:
        if isinstance(a, dict) and a.get("title"):
            pr = a.get("priority") if a.get("priority") in ("High", "Medium", "Low") else "Medium"
            acts.append(dict(priority=pr, timeframe=str(a.get("timeframe") or ""), title=str(a["title"]), rationale=str(a.get("rationale") or "")))
    if acts:
        out["actions"] = acts
    return out
