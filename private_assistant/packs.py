"""Sample document packs (all content is fictional)."""
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

PACKS = {
    "clinic": {
        "label": "Houston clinic: employee handbook + patient intake policy",
        "short": "Houston clinic",
        "icon": "🏥",
        "files": ["Bayou_City_Clinic_Employee_Handbook.pdf", "Bayou_City_Clinic_Patient_Intake_Policy.docx"],
        "starters": [
            "How much PTO do employees with 3 to 5 years of service earn?",
            "What should I do if I get a needlestick injury?",
            "How quickly must a suspected privacy breach be reported?",
            "What do new patients need to bring to their first appointment?",
            "How does the clinic decide to close during a hurricane?",
        ],
    },
    "law": {
        "label": "Law firm: engagement letter + PI case intake procedures",
        "short": "Law firm",
        "icon": "⚖️",
        "files": ["Harlan_Pierce_Engagement_Letter_Template.docx", "Harlan_Pierce_PI_Case_Intake_Procedures.pdf"],
        "starters": [
            "What percentage fee does the firm charge if a lawsuit is filed?",
            "Who pays the case costs if we don't win?",
            "How fast must a conflict check be completed?",
            "How often will the client get a status update?",
            "When are preservation letters sent and to whom?",
        ],
    },
    "energy": {
        "label": "Energy services: safety manual + equipment maintenance SOP",
        "short": "Energy services",
        "icon": "🛢️",
        "files": ["Gulf_Ridge_HSE_Safety_Manual.pdf", "Gulf_Ridge_Equipment_Maintenance_SOP.docx"],
        "starters": [
            "At what ppm do the H2S alarms trigger and what do we do?",
            "How often are portable gas detectors fully calibrated?",
            "What are the steps for lockout/tagout?",
            "How long is a hot work permit valid and what is the fire watch rule?",
            "How quickly must a priority 1 work order be answered?",
        ],
    },
}


def pack_files(key: str) -> list:
    """Return [(file_name, bytes)] for a sample pack (reads the repo's sample files, not user data)."""
    return [(n, (SAMPLE_DIR / n).read_bytes()) for n in PACKS[key]["files"] if (SAMPLE_DIR / n).exists()]
