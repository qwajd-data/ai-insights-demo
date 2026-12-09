"""Synthetic dataset generator for the AI Report & Insight Automation demo.

Everything here is FICTIONAL: no real people, patients, clients or companies.
Business names are made up; names are random first-name/initial combinations.
Datasets are seeded, so they are reproducible.

Each dataset deliberately contains a few planted trends / issues so the
analysis has something interesting to find (see PLANTED_STORIES).
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

PLANTED_STORIES = {
    "clinic": [
        "Sugar Land wait times worsen from September (new check-in system rollout).",
        "Billing confusion rises across all sites after new statements launch in October.",
        "Pearland has recurring phone / scheduling access complaints.",
        "The Heights is consistently praised for staff and bedside manner.",
        "A handful of urgent safety / privacy incidents are buried in the comments.",
    ],
    "law": [
        "Galleria office callback delays grow from September.",
        "Employment-law inquiries spike in October; family-law inquiries spike in November.",
        "Several intake notes contain time-critical deadlines (served papers, limitations, hearings).",
        "Fee-concern language appears more often in The Woodlands notes.",
    ],
    "energy": [
        "Baytown parts-delay reports climb from September (supplier backorder).",
        "Channelview shows a cluster of lifting / crane near-miss reports.",
        "Handheld ticketing-app crashes affect all yards after the October update.",
        "A few gas-leak / H2S / injury reports require immediate escalation.",
    ],
}

FIRST = ["Alex", "Maria", "James", "Priya", "Daniel", "Aisha", "Carlos", "Linda", "Omar", "Grace",
         "Tyrone", "Sofia", "Kevin", "Nadia", "Brandon", "Elena", "Marcus", "Hannah", "Victor", "Tina"]


def _pick(rng, seq):
    return rng.choice(seq)


def _fill(rng: random.Random, tpl: str, slots: dict) -> str:
    out = tpl
    for k, v in slots.items():
        token = "{" + k + "}"
        while token in out:
            val = v(rng) if callable(v) else rng.choice(v)
            out = out.replace(token, str(val), 1)
    return out


def _compose(rng, themes, chosen, slots, extra=None):
    parts = []
    for name in chosen:
        t = themes[name]
        parts.append(_fill(rng, rng.choice(t["s"]), slots))
    if extra:
        parts.append(extra)
    return " ".join(parts)


def _gen(rng, n, start, end, locations, loc_w, themes, weight_fn, slots, urgent, closers,
         rating_noise=0.7):
    span = (end - start).days
    rows = []
    # pre-place urgent items at random dates
    urgent_slots = {i: u for i, u in zip(rng.sample(range(n), len(urgent)), urgent)}
    for i in range(n):
        d = start + timedelta(days=rng.randint(0, span))
        t = (d - start).days / span
        loc = rng.choices(locations, weights=loc_w)[0]
        names = list(themes)
        w = [max(0.0, weight_fn(nm, loc, t) * themes[nm]["w"]) for nm in names]
        k = 1 if rng.random() < 0.55 else 2
        chosen = []
        for _ in range(k):
            c = rng.choices(names, weights=w)[0]
            if c not in chosen:
                chosen.append(c)
        pol = sum(themes[c]["p"] for c in chosen) / len(chosen)
        extra = None
        if i in urgent_slots:
            extra = _fill(rng, urgent_slots[i][0], slots)
            pol = urgent_slots[i][1]
        text = _compose(rng, themes, chosen, slots, extra)
        if extra is None and rng.random() < 0.18:
            text += " " + rng.choice(closers[0] if pol >= 0 else closers[1])
        rating = round(min(5, max(1, 3 + pol * 2 + rng.gauss(0, rating_noise))))
        rows.append((d, loc, rating, text))
    rows.sort(key=lambda r: r[0])
    return rows


# ---------------------------------------------------------------------------------------------
# 1) Clinic patient surveys
# ---------------------------------------------------------------------------------------------
def make_clinic(seed=11, n=300) -> pd.DataFrame:
    rng = random.Random(seed)
    locations = ["Katy", "Sugar Land", "The Heights", "Pearland", "Spring"]
    slots = {
        "n": lambda r: r.choice([25, 30, 35, 40, 45, 50, 55, 60, 75]),
        "doc": ["Alvarez", "Nguyen", "Patel", "Okafor", "Brooks", "Hernandez", "Kim", "Sullivan"],
        "staff": ["Marisol", "Dre", "Kayla", "Tom", "Beatriz", "Jamal", "the nurse", "the receptionist"],
        "cond": ["blood pressure", "diabetes", "back pain", "asthma", "migraines", "allergies", "thyroid issue"],
        "amt": ["$212", "$340", "$95", "$480", "$160", "$275"],
        "k": [3, 4, 5, 6],
        "d": [6, 8, 10, 12, 14],
        "t1": ["9:15", "10:30", "1:45", "2:30", "3:15"],
    }
    themes = {
        "wait": dict(w=1.0, p=-0.75, s=[
            "I had a long wait: {n} minutes past my appointment time before anyone called me back.",
            "The waiting room was packed and I sat for {n} minutes even though I had a scheduled slot.",
            "My appointment was at {t1} but the wait was almost an hour before I was seen.",
            "Long wait times again. The front desk could not tell me how much longer the wait would be.",
            "Check-in was slow and the new kiosk kept freezing, so the wait grew and visits ran late.",
            "I understand clinics run behind, but waiting {n} minutes every visit is too much."]),
        "staff": dict(w=1.3, p=0.8, s=[
            "{staff} on the front desk staff was warm and remembered my name.",
            "The staff, from the front desk to the nurses, were friendly, patient and professional.",
            "The nursing staff took their time and explained everything about my {cond}.",
            "The staff made me feel welcome and never rushed me.",
            "Such a kind and helpful staff. They went out of their way to fit me in."]),
        "doctor": dict(w=1.2, p=0.85, s=[
            "My doctor, Dr. {doc}, really listened and answered all my questions about my {cond}.",
            "The doctor, Dr. {doc}, explained my treatment plan clearly and I feel confident about it.",
            "Best doctor I have had in years. Thorough, caring and never made me feel rushed.",
            "My doctor, Dr. {doc}, followed up personally about my {cond} which I really appreciated."]),
        "billing": dict(w=0.5, p=-0.7, s=[
            "I received a bill for {amt} that does not match what the front desk quoted me.",
            "The new billing statements are confusing and I cannot tell what insurance actually paid.",
            "I spent 40 minutes on hold with billing trying to dispute a charge.",
            "Got charged a copay twice on my bill and it took three calls to get it corrected.",
            "Billing is a mess. Nobody could explain the {amt} balance on my bill."]),
        "phone": dict(w=0.5, p=-0.7, s=[
            "Nobody answers the phone. I called {k} times before giving up and driving over.",
            "It is very hard to get a same-week appointment by phone and the online scheduler shows nothing open.",
            "I left two voicemails on the phone line to reschedule and never got a call back.",
            "The phone tree is frustrating and I was transferred and dropped twice.",
            "Getting an appointment took weeks because nobody returns phone calls."]),
        "portal": dict(w=0.5, p=0.4, s=[
            "The patient portal makes it easy to see lab results and message my doctor.",
            "I love the patient portal for requesting refills online. Quick and painless.",
            "The portal keeps logging me out and I could not download my results.",
            "Online check-in through the portal saved me time, though it is a little clunky."]),
        "facility": dict(w=0.6, p=0.3, s=[
            "The office is clean, modern and easy to find with plenty of parking.",
            "Parking lot is always full and the restrooms could use attention.",
            "The office exam rooms were spotless and comfortable.",
            "The office building is a bit hard to navigate but the signage helped once I found the entrance."]),
        "telehealth": dict(w=0.4, p=0.75, s=[
            "My telehealth visit was convenient and the video quality was great.",
            "Telehealth saved me a trip across town and the doctor still covered everything.",
            "Virtual visit was easy to set up and started right on time."]),
        "followup": dict(w=0.45, p=-0.65, s=[
            "Still waiting for my lab results. It has been {d} days and no one has called with a follow-up.",
            "I was told someone would call with a follow-up on my referral and I never heard back.",
            "Follow-up after my visit was poor. I had to chase down my test results myself."]),
        "kids": dict(w=0.35, p=0.9, s=[
            "My kids actually like coming to this pediatric office. The pediatric team is wonderful with them.",
            "Great pediatric care. Patient and gentle with my kids and toddler during shots."]),
    }

    def weight(theme, loc, t):
        m = 1.0
        if theme == "wait" and loc == "Sugar Land":
            m *= 1.0 if t < 0.55 else 5.5   # new check-in system
        if theme == "wait" and loc != "Sugar Land":
            m *= 0.7
        if theme == "billing":
            m *= 0.35 if t < 0.65 else 3.8  # new statements Oct
        if theme == "phone" and loc == "Pearland":
            m *= 4.5
        if theme == "phone" and loc != "Pearland":
            m *= 0.5
        if loc == "The Heights" and theme in ("staff", "doctor"):
            m *= 2.0
        if loc == "The Heights" and theme in ("wait", "billing", "phone"):
            m *= 0.4
        if theme == "telehealth" and loc == "Spring":
            m *= 2.0
        if theme == "kids" and loc == "Katy":
            m *= 2.5
        return m

    urgent = [
        ("I was given the wrong dose on my prescription and felt dizzy for hours. The pharmacy caught the error.", -0.9),
        ("When I told the front desk I had chest pain I was asked to wait 40 minutes before anyone checked on me.", -1.0),
        ("My son had an allergic reaction to the medication that was prescribed and no one has called us back.", -1.0),
        ("My records were emailed to another patient by mistake. That is a serious privacy violation.", -0.95),
        ("A staff member made a rude comment about my accent and I am considering filing a formal complaint.", -0.85),
        ("The doctor missed that I am allergic to penicillin even though it is on my chart.", -0.95),
        ("My elderly father fell in the hallway and nobody came to help for several minutes.", -0.9),
    ]
    closers = (["Would definitely recommend.", "Thank you!", "I will be back."],
               ["I am considering switching clinics.", "Please fix this.", "Disappointed overall."])
    rows = _gen(rng, n, date(2026, 6, 1), date(2026, 11, 30), locations, [3, 3, 2.5, 2.5, 2],
                themes, weight, slots, urgent, closers)
    return pd.DataFrame(
        [(f"PS-{i+1:04d}", d.isoformat(), loc, r, rng.choice(["Primary care", "Pediatrics", "Follow-up", "Annual physical", "Sick visit"]), txt)
         for i, (d, loc, r, txt) in enumerate(rows)],
        columns=["response_id", "date", "location", "rating", "visit_type", "comment"])


# ---------------------------------------------------------------------------------------------
# 2) Law firm client intake notes
# ---------------------------------------------------------------------------------------------
def make_law(seed=22, n=200) -> pd.DataFrame:
    rng = random.Random(seed)
    locations = ["Downtown", "Galleria", "The Woodlands"]
    slots = {
        "road": ["I-45", "the Beltway 8 feeder", "US-59", "Westheimer", "I-10 near Katy", "the Gulf Freeway"],
        "yrs": [4, 7, 11, 15, 19, 23],
        "amt": ["$8,400", "$17,000", "$32,500", "$54,000", "$6,200"],
        "days": [2, 3, 4, 5],
        "src": ["a former client who was happy with the outcome", "a coworker who recommended the firm", "the state bar referral line", "a family friend who is a past client"],
    }
    themes = {
        "pi": dict(w=1.2, p=0.1, s=[
            "Prospective client had a car accident, rear-ended on {road}, and is treating for neck and back pain. The other driver's insurer has already called twice.",
            "Caller was injured in a truck accident and has ER bills. Wants to know if the accident claim is worth pursuing.",
            "Slip and fall accident at a grocery store, documented with photos. Client has a knee injury and missed work.",
            "Client hurt in a commercial vehicle accident. Has the police report and is still in physical therapy."]),
        "family": dict(w=0.8, p=-0.2, s=[
            "Seeking a divorce after {yrs} years of marriage. Concerned about custody of two children and the house.",
            "Wants to modify child support and custody terms after a job change in this divorce decree.",
            "Contested custody matter in a divorce. Other parent recently relocated and client wants to understand options."]),
        "employment": dict(w=0.7, p=-0.2, s=[
            "Laid off last week by the employer with no severance. Believes it was retaliation after raising a wage concern with HR.",
            "Client says employer has not paid overtime for months and wants to know about a wage claim.",
            "Reports workplace discrimination and a recent demotion after returning from medical leave."]),
        "immigration": dict(w=0.5, p=0.0, s=[
            "Needs immigration help with an employment-based green card. The employer's counsel has stopped responding.",
            "Family-based immigration petition for spouse. Client wants a consultation about timelines and documents.",
            "Asking about immigration work authorization renewal before it expires."]),
        "business": dict(w=0.6, p=0.0, s=[
            "Small business owner with a business contract dispute over unpaid invoices of {amt}.",
            "Business owner is forming an LLC with a partner and needs a business operating agreement reviewed.",
            "Business landlord dispute over commercial lease terms and a security deposit."]),
        "estate": dict(w=0.5, p=0.1, s=[
            "Wants to set up a will and trust for estate planning. Recently lost a parent and the estate has no probate filed.",
            "Needs estate planning help with guardianship for an aging parent; medical power of attorney paperwork ready."]),
        "prior_counsel": dict(w=0.5, p=-0.7, s=[
            "Client is frustrated that two previous firms never returned calls.",
            "Previous attorney stopped communicating and client feels ignored. Looking for a firm that answers questions.",
            "Client felt brushed off by a previous law firm and wants regular updates this time."]),
        "fees": dict(w=0.4, p=-0.45, s=[
            "Worried about fees and asked about contingency fee options and payment plans.",
            "Client concerned about the retainer fee size and wants a clear fee estimate up front.",
            "Asked whether there are hidden fees. Wants a written fee agreement."]),
        "callback": dict(w=0.3, p=-0.8, s=[
            "Client says our callback took {days} days after submitting the web form.",
            "Caller reports leaving a voicemail and not receiving a callback for several days.",
            "Client upset about our slow callback and nearly signed with a competitor."]),
        "positive": dict(w=0.9, p=0.9, s=[
            "Client said the intake specialist was patient and the consultation made them feel at ease.",
            "Referred by {src}. Client is eager to get started.",
            "Very prepared and organized. Client appreciated how quickly we scheduled the consultation.",
            "Client praised the clear explanation of next steps in the same-day consultation."]),
        "documents": dict(w=0.5, p=0.2, s=[
            "Client already has documents ready to send: the police report, photos and medical bills.",
            "Documents requested: ID, contract copy and any correspondence. Client will upload documents via the secure portal."]),
        "conflict": dict(w=0.2, p=0.0, s=[
            "Possible conflict check needed. The opposing party's name resembles an existing client.",
            "Conflict check pending before any substantive advice is given."]),
    }

    def weight(theme, loc, t):
        m = 1.0
        if theme == "callback":
            m *= (6.5 if loc == "Galleria" and t > 0.45 else 0.5)
        if theme == "employment":
            m *= 4.5 if 0.55 < t < 0.85 else 0.8
        if theme == "family":
            m *= 3.8 if t >= 0.85 else 0.9
        if theme == "fees" and loc == "The Woodlands":
            m *= 3.0
        if theme == "pi" and loc == "Downtown":
            m *= 1.5
        return m

    urgent = [
        ("Client was served with a petition 12 days ago and the answer is due in 8 days.", -0.6),
        ("The statute of limitations expires next month on a medical malpractice claim.", -0.5),
        ("Client reports ongoing threats from a spouse and is asking for an emergency protective order.", -0.9),
        ("A hearing is set for Friday and the client currently has no counsel.", -0.6),
        ("Client was arrested last night and the family is calling from the jail asking for help.", -0.8),
        ("Client received an eviction notice with a 3-day deadline to vacate.", -0.7),
        ("Opposing counsel has threatened sanctions if discovery is not produced by Thursday.", -0.6),
        ("Client was served with a temporary restraining order and a hearing is tomorrow morning.", -0.7),
    ]
    closers = (["Consult scheduled.", "Client is motivated to move quickly."],
               ["Client sounded stressed on the call.", "Needs a fast response."])
    rows = _gen(rng, n, date(2026, 6, 1), date(2026, 11, 30), locations, [4, 3, 2.5],
                themes, weight, slots, urgent, closers, rating_noise=0.8)
    return pd.DataFrame(
        [(f"IN-{i+1:04d}", d.isoformat(), loc, r, rng.choice(["Phone", "Web form", "Walk-in", "Referral"]), txt)
         for i, (d, loc, r, txt) in enumerate(rows)],
        columns=["intake_id", "date", "office", "rating", "channel", "intake_note"])


# ---------------------------------------------------------------------------------------------
# 3) Energy services field reports
# ---------------------------------------------------------------------------------------------
def make_energy(seed=33, n=200) -> pd.DataFrame:
    rng = random.Random(seed)
    locations = ["Baytown", "Channelview", "Pasadena", "Katy Shop"]
    slots = {
        "unit": ["P-101", "P-204", "C-17", "HX-3", "V-88", "T-12", "P-330"],
        "hrs": [2, 3, 4, 6, 8],
        "days": [3, 5, 7, 10, 14],
        "part": ["mechanical seal", "bearing set", "gasket kit", "control valve actuator", "pressure transmitter"],
    }
    themes = {
        "pump": dict(w=1.2, p=-0.1, s=[
            "Replaced {part} on pump {unit} after vibration alarm. Pump tested and returned to service.",
            "Centrifugal pump {unit} tripped on high temperature. Found worn pump bearings and recommended a full overhaul.",
            "Pump seal failure on {unit} caused a minor leak. Replaced the pump seal and restarted without issues."]),
        "valve": dict(w=0.9, p=-0.2, s=[
            "Valve {unit} was passing and leaking at the packing. Repacked and torqued to spec.",
            "Control valve on {unit} sticking. Cleaned the valve actuator and recalibrated positioner.",
            "Relief valve {unit} lifted below set pressure. Valve replaced and tagged for follow-up testing."]),
        "parts": dict(w=0.4, p=-0.7, s=[
            "Job delayed {days} days waiting on parts: the {part}. Supplier shows backorder with no firm date.",
            "Could not complete repair on {unit} because the parts, a {part}, had not arrived. Customer is frustrated.",
            "Parts shipment arrived incomplete again and the crew stood by for {hrs} hours.",
            "Another delay on parts from the supplier. We had to take {unit} offline longer than planned."]),
        "access": dict(w=0.5, p=-0.5, s=[
            "Crew waited {hrs} hours at the gate for site access and a permit signoff.",
            "Customer was not ready for the scheduled shutdown so site access was delayed and the crew lost most of the shift.",
            "Delayed by hot work permit approval and site escorts not available."]),
        "ahead": dict(w=1.0, p=0.8, s=[
            "Job completed ahead of schedule and the customer signed off the same day.",
            "Turnaround finished a day early with no rework. Client operations manager was pleased.",
            "Repair completed on time and under budget. Customer thanked the crew."]),
        "praise": dict(w=0.7, p=0.9, s=[
            "Customer praised the crew for professionalism and a clean work area.",
            "Customer praised the clear communication and daily updates from the crew lead.",
            "Customer praised the teamwork and asked for the same crew on the next outage."]),
        "paperwork": dict(w=0.5, p=-0.45, s=[
            "Spent {hrs} hours on paperwork because job tickets did not match the work order numbers.",
            "Permit and JSA paperwork was incomplete and had to be redone before work could start.",
            "Customer billing paperwork requires duplicate entry between the handheld and the paper log."]),
        "app": dict(w=0.25, p=-0.6, s=[
            "The handheld ticketing app crashed twice and I lost my notes for the job.",
            "The app update broke photo uploads. Had to email pictures from my phone.",
            "The ticket app would not sync at the site and the crew re-entered everything at the shop."]),
        "ppe": dict(w=0.7, p=0.6, s=[
            "Safety toolbox talk held before work and PPE checks completed. No incidents.",
            "Safety check: all crew members had the required PPE and gas monitors calibrated before entry.",
            "Pre-job safety meeting covered lockout tagout and confined space procedures. Zero safety incidents."]),
        "nearmiss": dict(w=0.2, p=-0.6, s=[
            "Near miss while lifting a motor with the crane. Load swung when the rigger lost sight of the signal person.",
            "Near miss: spotter was not in position during a crane lift and the load came close to a pipe rack. Work stopped for review.",
            "Near miss reported: a loose sling shackle was caught during pre-lift inspection."]),
        "crew": dict(w=0.4, p=-0.35, s=[
            "Crew was short a technician, so staffing meant {hrs} hours of overtime to finish the job.",
            "Understaffed again. Crew staffing suffered when two techs were pulled to another site mid-shift.",
            "Crew fatigue was a concern after back-to-back night shifts and overtime."]),
        "pm": dict(w=0.6, p=0.5, s=[
            "Preventive maintenance on {unit} found early wear and avoided an unplanned shutdown.",
            "Preventive maintenance visit completed. Oil analysis looked good and no issues were found."]),
    }

    def weight(theme, loc, t):
        m = 1.0
        if theme == "parts":
            m *= (7.0 if loc == "Baytown" and t > 0.5 else 0.6)
        if theme == "nearmiss":
            m *= (8.0 if loc == "Channelview" else 0.5)
        if theme == "app":
            m *= (6.0 if t > 0.68 else 0.2)
        if theme == "access" and loc == "Pasadena":
            m *= 2.0
        if theme == "ahead" and loc == "Katy Shop":
            m *= 1.8
        if theme == "crew" and loc == "Katy Shop":
            m *= 2.0
        return m

    urgent = [
        ("Gas leak detected near flange on {unit}. The area was evacuated and has not yet been cleared.", -0.9),
        ("H2S alarm sounded during the job and one crew member reported feeling lightheaded.", -1.0),
        ("A technician injured his hand while removing a coupling guard and was sent for medical evaluation.", -0.85),
        ("Pressure vessel {unit} was found operating above its rated limit. Needs immediate engineering review.", -0.9),
        ("Scaffolding around {unit} looked unsafe with missing toe boards and an untagged platform.", -0.8),
        ("Small fire in the electrical panel during startup, extinguished by the crew. Unit is shut down.", -0.95),
        ("Oily water spilled toward a storm drain before the crew deployed a containment boom.", -0.8),
    ]
    closers = (["Customer satisfied.", "No follow-up required."],
               ["Follow-up needed.", "Customer was not happy with the delay."])
    rows = _gen(rng, n, date(2026, 6, 1), date(2026, 11, 30), locations, [3, 2.5, 2.5, 2],
                themes, weight, slots, urgent, closers)
    techs = [f"{rng.choice(FIRST)[0]}. {rng.choice(['Reyes', 'Boone', 'Tran', 'Walker', 'Dubois', 'Singh'])}" for _ in range(8)]
    return pd.DataFrame(
        [(f"FR-{i+1:04d}", d.isoformat(), loc, r, rng.choice(["Rotating equipment", "Valves", "Turnaround", "Inspection", "Emergency call-out"]), txt)
         for i, (d, loc, r, txt) in enumerate(rows)],
        columns=["report_id", "date", "yard", "job_score", "job_type", "field_notes"])


DATASETS = {
    "Houston multi-location clinic: patient surveys (300)": dict(
        file="clinic_patient_surveys.csv", fn=make_clinic, key="clinic", rows=300,
        text="comment", date="date", location="location", rating="rating",
        blurb="Fictional 'Brazos Willow Family Care' with 5 Houston-area clinics. Free-text patient survey comments."),
    "Houston law firm: client intake notes (200)": dict(
        file="lawfirm_intake_notes.csv", fn=make_law, key="law", rows=200,
        text="intake_note", date="date", location="office", rating="rating",
        blurb="Fictional 'Harlow Quinn LLP' with 3 offices. Staff-written intake notes plus client-reported intake rating."),
    "Houston energy services: field service reports (200)": dict(
        file="energy_field_reports.csv", fn=make_energy, key="energy", rows=200,
        text="field_notes", date="date", location="yard", rating="job_score",
        blurb="Fictional 'Gulf Prairie Energy Services' with 4 yards. Technician field notes plus customer job score."),
}


def generate_all(force: bool = False) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for meta in DATASETS.values():
        p = DATA_DIR / meta["file"]
        if force or not p.exists():
            meta["fn"]().to_csv(p, index=False)


if __name__ == "__main__":
    generate_all(force=True)
    for m in DATASETS.values():
        df = pd.read_csv(DATA_DIR / m["file"])
        print(m["file"], df.shape)
