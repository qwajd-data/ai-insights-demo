"""End-to-end verification: run with  python scripts/verify.py   (writes verification-results.md)."""
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["PA_ALLOW_PRIVATE_ENDPOINTS"] = "1"  # lets the BYO test talk to the local mock server

from streamlit.testing.v1 import AppTest  # noqa: E402

from private_assistant import core  # noqa: E402
from private_assistant.packs import PACKS, pack_files  # noqa: E402
from private_assistant import ui  # noqa: E402
from mock_llm_server import make_server  # noqa: E402

RESULTS = []
FAILS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    if not cond:
        FAILS.append(name)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


# expected: (answer must contain ALL of these substrings (case-insens.), file expected among citations)
EXPECT = {
    "clinic": [
        (["17 days"], "Employee_Handbook"),
        (["2 hours", "supervisor"], "Employee_Handbook"),
        (["24 hours", "privacy officer"], "Employee_Handbook"),
        (["photo id", "insurance card"], "Intake_Policy"),
        (["clinic director", "5:30"], "Employee_Handbook"),
    ],
    "law": [
        (["40 percent"], "Engagement_Letter"),
        (["owes nothing"], "Engagement_Letter"),
        (["4 business hours"], "Intake_Procedures"),
        (["30 days"], "Engagement_Letter"),
        (["3 business days", "preservation letters"], "Intake_Procedures"),
    ],
    "energy": [
        (["10 ppm", "15 ppm"], "Safety_Manual"),
        (["every 30 days", "full calibration"], "Maintenance_SOP"),
        (["verify zero energy", "isolate"], "Safety_Manual"),
        (["12 hours", "30 minutes"], "Safety_Manual"),
        (["4 hours"], "Maintenance_SOP"),
    ],
}
OFF_TOPIC = ["What is the capital of France?", "Who won the 2018 World Cup?", "What is the best pizza in Houston?",
             "How do I bake sourdough bread?", "What is the stock price of Tesla?", "Explain quantum computing",
             "Does the clinic offer pet insurance?", "What is the CEO salary?"]


def answer_text(at):
    msgs = [m for m in at.chat_message if m.avatar == "assistant" or True]
    return msgs[-1]


def last_assistant_md(at):
    md = [x.value for x in at.chat_message[-1].markdown]
    return "\n".join(md)


def new_app():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90)
    at.run()
    at.switch_page("views/private_assistant.py").run()
    assert not at.exception, at.exception
    return at


def snapshot(paths):
    out = {}
    for base in paths:
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in (".venv", "__pycache__", "fastembed_cache", "screenshots", ".git")]
            for f in fn:
                p = os.path.join(dp, f)
                try:
                    out[p] = os.stat(p).st_mtime_ns
                except OSError:
                    pass
    return out


# ------------------------------------------------------------------------------------------------
print("== 1. Document parsing (all 5 formats) ==")
idx = core.SessionIndex(None)
for key, p in PACKS.items():
    for name, data in pack_files(key):
        ok, msg = idx.add_file(name, data, f"pack:{key}")
        check(f"parse {name}", ok, msg)
pages = {c.page for c in idx.chunks if c.file.endswith(".pdf")}
check("PDF chunks carry page numbers", pages and None not in pages, str(pages))
dx = [c for c in idx.chunks if c.file.endswith(".docx")]
check("DOCX chunks carry section headings", sum(1 for c in dx if c.section) >= len(dx) - 3 and any("Attorney" in c.section for c in dx), f"{sum(1 for c in dx if c.section)}/{len(dx)}")
t_ok, _ = core.SessionIndex(None).add_file("n.txt", b"Vacation policy\n\nStaff get 10 days.\n", "upload")
m_ok, _ = core.SessionIndex(None).add_file("n.md", b"# Leave\n\nStaff get **10 days** of leave.\n\n## Sick\n\n5 days sick.\n", "upload")
csv_idx = core.SessionIndex(None)
c_ok, _ = csv_idx.add_file("clients.csv", b"name,city,plan\nAcme,Houston,Gold\nBeta LLC,Katy,Silver\n", "upload")
check("parse TXT / MD / CSV", t_ok and m_ok and c_ok)
r = csv_idx.search("which plan is Beta LLC on?")
check("CSV retrieval + row citation", r.relevant and "rows 1-2" in r.hits[0].chunk.citation, str([h.chunk.citation for h in r.hits]))
bad = core.SessionIndex(None)
check("empty file rejected gracefully", not bad.add_file("e.txt", b"", "upload")[0])
check("corrupt PDF rejected gracefully", not bad.add_file("x.pdf", b"%PDF-1.4 garbage", "upload")[0])
check("unsupported type rejected", not bad.add_file("x.exe", b"MZ", "upload")[0])
check("oversize file rejected", not bad.add_file("big.txt", b"a" * (core.MAX_FILE_MB * 1024 * 1024 + 1), "upload")[0])

# ------------------------------------------------------------------------------------------------
print("== 2. Starter questions per pack through the real UI (AppTest) ==")
disk_before = snapshot([str(ROOT), "/tmp"])
latencies = []
for key, p in PACKS.items():
    at = new_app()
    at.selectbox(key="pa_pack_sel").select(key).run()
    check(f"[{key}] pack loads", len(at.session_state.pa_index.files) == 2 and not at.exception)
    for q, (terms, fname) in zip(p["starters"], EXPECT[key]):
        t0 = time.time()
        at.chat_input[0].set_value(q).run()
        latencies.append(time.time() - t0)
        md = last_assistant_md(at)
        low = md.lower()
        cited = re.findall(r"\*\((.*?)\)\*", md)
        check(f"[{key}] answer grounded: {q[:48]}…", not at.exception and all(t in low for t in terms), f"missing {[t for t in terms if t not in low]}")
        check(f"[{key}]   inline citation w/ file + page/section", any(fname in c and ("p." in c or "\u201c" in c) for c in cited), str(cited[:2]))
        check(f"[{key}]   sources expander shows passages", len(at.chat_message[-1].expander) > 0 and "Sources" in at.chat_message[-1].expander[0].label)
    for q in OFF_TOPIC:
        at.chat_input[0].set_value(q).run()
        md = last_assistant_md(at)
        check(f"[{key}] refuses to guess: {q[:40]}", "couldn't find anything" in md and "(" + "Bayou" not in md and not at.exception)
    aud = at.session_state.pa_audit
    check(f"[{key}] audit log has {len(aud)} entries, none left sandbox", len(aud) == 5 + len(OFF_TOPIC) and all(a["Left sandbox?"] == "No" for a in aud))

# ------------------------------------------------------------------------------------------------
print("== 3. Wipe + isolation ==")
a = new_app()
b = new_app()
a.selectbox(key="pa_pack_sel").select("clinic").run()
a.chat_input[0].set_value("How much PTO do employees with 3 to 5 years of service earn?").run()
check("session B does not see session A's documents", len(b.session_state.pa_index.chunks) == 0 and len(a.session_state.pa_index.chunks) > 0)
check("sessions have different ids / index objects", a.session_state.pa_session_id != b.session_state.pa_session_id and a.session_state.pa_index is not b.session_state.pa_index)
b.chat_input[0].set_value("How much PTO do employees with 3 to 5 years of service earn?").run()
check("session B can't answer from A's data", "No documents are loaded" in last_assistant_md(b))
a.text_input(key="pa_api_key") if False else None
a.button(key="pa_wipe_btn").click().run()
check("wipe: no exception", not a.exception, str(a.exception))
check("wipe: index empty", len(a.session_state.pa_index.chunks) == 0 and len(a.session_state.pa_index.files) == 0)
check("wipe: chat + audit cleared", a.session_state.pa_messages == [] and a.session_state.pa_audit == [])
check("wipe: pack selection reset, mode back to local", a.session_state.pa_pack_sel == "none" and a.session_state.pa_mode == ui.LOCAL_MODE)
check("wipe: UI shows empty state", len(a.chat_message) == 0)

# ------------------------------------------------------------------------------------------------
print("== 4. Redaction ==")
red = core.Redactor()
src = ("Jane, DOB: 04/12/1985, SSN 123-45-6789, cell (713) 555-0142 or 713-555-0199, jane.sample@example.com, "
       "card 4111 1111 1111 1111, member ID GPH-554-210-77. Not a card: 1234 5678 9012 3456. Date 2026-12-08.")
out = red.redact(src)
for raw in ["04/12/1985", "123-45-6789", "(713) 555-0142", "713-555-0199", "jane.sample@example.com", "4111 1111 1111 1111", "GPH-554-210-77"]:
    check(f"redacts {raw}", raw not in out)
check("keeps non-PII (invalid card, ISO date)", "1234 5678 9012 3456" in out and "2026-12-08" in out)
check("restore() round-trips", red.restore(out) == src)
check("same value -> same placeholder", red.redact("a@b.com and a@b.com").count("[EMAIL_") == 2 and len(set(re.findall(r"\[EMAIL_\d+\]", red.redact("a@b.com and a@b.com")))) == 1)

# ------------------------------------------------------------------------------------------------
print("== 5. Bring-your-own-key mode against a local mock endpoint ==")
srv, received = make_server()
base = f"http://127.0.0.1:{srv.server_port}/v1"
at = new_app()
at.selectbox(key="pa_pack_sel").select("clinic").run()
at.radio(key="pa_mode").set_value(ui.BYO_MODE).run()
at.chat_input[0].set_value("What does the example completed intake record contain?").run()
check("BYO without config: blocked, nothing sent", len(received) == 0 and "Enter a base URL" in last_assistant_md(at))
at.text_input(key="pa_base_url").set_value(base).run()
at.text_input(key="pa_api_key").set_value("sk-test-SECRET-123").run()
at.text_input(key="pa_model").set_value("mock-model").run()
at.chat_input[0].set_value("What does the example completed intake record contain? Give the email and SSN.").run()
check("BYO: no exception", not at.exception, str(at.exception))
check("BYO: exactly one outbound call", len(received) == 1, str(len(received)))
if received:
    req = received[0]
    payload = " ".join(m["content"] for m in req["body"]["messages"])
    for raw in ["jane.sample@example.com", "123-45-6789", "(713) 555-0142", "04/12/1985", "GPH-554-210-77"]:
        check(f"BYO payload contains no raw {raw}", raw not in payload)
    check("BYO payload has placeholders", "[EMAIL_1]" in payload and "[SSN_1]" in payload)
    check("BYO payload = question + passages only (no full documents)", len(payload) < 6000, f"{len(payload)} chars")
    check("BYO auth header sent to endpoint", req["headers"].get("Authorization") == "Bearer sk-test-SECRET-123")
    md = last_assistant_md(at)
    check("BYO answer: placeholders restored locally on screen", "[EMAIL_1]" not in md and ("jane.sample@example.com" in md or "123-45-6789" in md or "(713) 555-0142" in md), md[:200])
    check("BYO answer: [1] converted to inline citation", re.search(r"\*\(Bayou_City_Clinic_Patient_Intake_Policy.docx", md) is not None, md[:300])
    last = at.session_state.pa_audit[-1]
    check("audit: shows redaction ran + left sandbox", "ran" in last["Redaction"] and last["Left sandbox?"].startswith("Yes"), str(last))
    check("API key never appears in audit/chat state", "SECRET" not in repr(at.session_state.pa_audit) + repr(at.session_state.pa_messages))
# redaction OFF path is labelled
at.toggle(key="pa_redact").set_value(False).run()
n_before = len(received)
at.chat_input[0].set_value("What does the example completed intake record contain? Give the email and SSN.").run()
check("redaction OFF: audit says OFF", "OFF" in at.session_state.pa_audit[-1]["Redaction"] and len(received) == n_before + 1)
# off-topic question in BYO mode must send nothing
n_before = len(received)
at.chat_input[0].set_value("What is the capital of France?").run()
check("BYO: irrelevant question sends nothing out", len(received) == n_before and at.session_state.pa_audit[-1]["Left sandbox?"] == "No")
# wipe clears key
at.button(key="pa_wipe_btn").click().run()
check("wipe clears API key + endpoint", "pa_api_key" not in at.session_state or not at.session_state["pa_api_key"])
srv.shutdown()
# unreachable endpoint -> graceful fallback
at2 = new_app()
at2.selectbox(key="pa_pack_sel").select("law").run()
at2.radio(key="pa_mode").set_value(ui.BYO_MODE).run()
at2.text_input(key="pa_base_url").set_value("http://127.0.0.1:9/v1").run()
at2.text_input(key="pa_api_key").set_value("k").run()
at2.text_input(key="pa_model").set_value("m").run()
at2.chat_input[0].set_value("What percentage fee does the firm charge if a lawsuit is filed?").run()
check("unreachable endpoint -> graceful local fallback", not at2.exception and "40 percent" in last_assistant_md(at2) and "failed" in at2.session_state.pa_audit[-1]["Left sandbox?"])

print("== 6. Endpoint safety (SSRF guard, default config) ==")
check("blocks cloud metadata IP", not core.endpoint_is_allowed("https://169.254.169.254/latest")[0])
check("blocks localhost/private by default", not core.endpoint_is_allowed("https://127.0.0.1/v1")[0] and not core.endpoint_is_allowed("https://10.0.0.5/v1")[0])
check("blocks plain http by default", not core.endpoint_is_allowed("http://example.com/v1")[0])
check("rejects non-http schemes", not core.endpoint_is_allowed("file:///etc/passwd", allow_private=True)[0])

print("== 7. No data written to disk ==")
disk_after = snapshot([str(ROOT), "/tmp"])
touched = [p for p in disk_after if p not in disk_before or disk_after[p] != disk_before.get(p)]
markers = [b"Bayou City", b"Harlan", b"Gulf Ridge", b"SECRET", b"jane.sample", b"PTO"]
leaks = []
for p in touched:
    if p.endswith((".pyc", "verification-results.md")):
        continue
    try:
        data = open(p, "rb").read(2_000_000)
    except OSError:
        continue
    if any(m in data for m in markers):
        leaks.append(p)
check("no files created/changed in project or /tmp contain any document text, question or API key", not leaks, str(leaks[:5]))
src_txt = (ROOT / "private_assistant" / "core.py").read_text() + (ROOT / "private_assistant" / "ui.py").read_text()
check("code has no file-write / tempfile calls", not re.search(r"open\([^)]*['\"][wa]b?['\"]|tempfile|\.write_(text|bytes)|shutil|sqlite|pickle|to_pickle", src_txt))

print()
avg = sum(latencies) / len(latencies)
print(f"{len(RESULTS) - len(FAILS)}/{len(RESULTS)} checks passed; avg answer latency {avg:.2f}s")
with open(ROOT / "docs" / "assistant-verification-results.md", "w") as f:
    f.write("# Verification results\n\nRun: `python scripts/verify.py` (Streamlit AppTest drives the real UI code).\n\n")
    f.write(f"**{len(RESULTS) - len(FAILS)}/{len(RESULTS)} checks passed** · average answer latency {avg:.2f}s (box CPU, includes the Streamlit rerun)\n\n")
    f.write("| Result | Check |\n|---|---|\n")
    for n, ok, d in RESULTS:
        f.write(f"| {'PASS' if ok else 'FAIL'} | {n.replace('|', '/')}{'' if ok or not d else ' (' + d.replace('|','/')[:120] + ')'} |\n")
sys.exit(1 if FAILS else 0)
