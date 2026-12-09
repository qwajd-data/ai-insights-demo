# Verification results

Run: `python scripts/verify.py` (Streamlit AppTest drives the real UI code).

**132/132 checks passed** · average answer latency 0.10s (box CPU, includes the Streamlit rerun)

| Result | Check |
|---|---|
| PASS | parse Bayou_City_Clinic_Employee_Handbook.pdf |
| PASS | parse Bayou_City_Clinic_Patient_Intake_Policy.docx |
| PASS | parse Harlan_Pierce_Engagement_Letter_Template.docx |
| PASS | parse Harlan_Pierce_PI_Case_Intake_Procedures.pdf |
| PASS | parse Gulf_Ridge_HSE_Safety_Manual.pdf |
| PASS | parse Gulf_Ridge_Equipment_Maintenance_SOP.docx |
| PASS | PDF chunks carry page numbers |
| PASS | DOCX chunks carry section headings |
| PASS | parse TXT / MD / CSV |
| PASS | CSV retrieval + row citation |
| PASS | empty file rejected gracefully |
| PASS | corrupt PDF rejected gracefully |
| PASS | unsupported type rejected |
| PASS | oversize file rejected |
| PASS | [clinic] pack loads |
| PASS | [clinic] answer grounded: How much PTO do employees with 3 to 5 years of s… |
| PASS | [clinic]   inline citation w/ file + page/section |
| PASS | [clinic]   sources expander shows passages |
| PASS | [clinic] answer grounded: What should I do if I get a needlestick injury?… |
| PASS | [clinic]   inline citation w/ file + page/section |
| PASS | [clinic]   sources expander shows passages |
| PASS | [clinic] answer grounded: How quickly must a suspected privacy breach be r… |
| PASS | [clinic]   inline citation w/ file + page/section |
| PASS | [clinic]   sources expander shows passages |
| PASS | [clinic] answer grounded: What do new patients need to bring to their firs… |
| PASS | [clinic]   inline citation w/ file + page/section |
| PASS | [clinic]   sources expander shows passages |
| PASS | [clinic] answer grounded: How does the clinic decide to close during a hur… |
| PASS | [clinic]   inline citation w/ file + page/section |
| PASS | [clinic]   sources expander shows passages |
| PASS | [clinic] refuses to guess: What is the capital of France? |
| PASS | [clinic] refuses to guess: Who won the 2018 World Cup? |
| PASS | [clinic] refuses to guess: What is the best pizza in Houston? |
| PASS | [clinic] refuses to guess: How do I bake sourdough bread? |
| PASS | [clinic] refuses to guess: What is the stock price of Tesla? |
| PASS | [clinic] refuses to guess: Explain quantum computing |
| PASS | [clinic] refuses to guess: Does the clinic offer pet insurance? |
| PASS | [clinic] refuses to guess: What is the CEO salary? |
| PASS | [clinic] audit log has 13 entries, none left sandbox |
| PASS | [law] pack loads |
| PASS | [law] answer grounded: What percentage fee does the firm charge if a la… |
| PASS | [law]   inline citation w/ file + page/section |
| PASS | [law]   sources expander shows passages |
| PASS | [law] answer grounded: Who pays the case costs if we don't win?… |
| PASS | [law]   inline citation w/ file + page/section |
| PASS | [law]   sources expander shows passages |
| PASS | [law] answer grounded: How fast must a conflict check be completed?… |
| PASS | [law]   inline citation w/ file + page/section |
| PASS | [law]   sources expander shows passages |
| PASS | [law] answer grounded: How often will the client get a status update?… |
| PASS | [law]   inline citation w/ file + page/section |
| PASS | [law]   sources expander shows passages |
| PASS | [law] answer grounded: When are preservation letters sent and to whom?… |
| PASS | [law]   inline citation w/ file + page/section |
| PASS | [law]   sources expander shows passages |
| PASS | [law] refuses to guess: What is the capital of France? |
| PASS | [law] refuses to guess: Who won the 2018 World Cup? |
| PASS | [law] refuses to guess: What is the best pizza in Houston? |
| PASS | [law] refuses to guess: How do I bake sourdough bread? |
| PASS | [law] refuses to guess: What is the stock price of Tesla? |
| PASS | [law] refuses to guess: Explain quantum computing |
| PASS | [law] refuses to guess: Does the clinic offer pet insurance? |
| PASS | [law] refuses to guess: What is the CEO salary? |
| PASS | [law] audit log has 13 entries, none left sandbox |
| PASS | [energy] pack loads |
| PASS | [energy] answer grounded: At what ppm do the H2S alarms trigger and what d… |
| PASS | [energy]   inline citation w/ file + page/section |
| PASS | [energy]   sources expander shows passages |
| PASS | [energy] answer grounded: How often are portable gas detectors fully calib… |
| PASS | [energy]   inline citation w/ file + page/section |
| PASS | [energy]   sources expander shows passages |
| PASS | [energy] answer grounded: What are the steps for lockout/tagout?… |
| PASS | [energy]   inline citation w/ file + page/section |
| PASS | [energy]   sources expander shows passages |
| PASS | [energy] answer grounded: How long is a hot work permit valid and what is … |
| PASS | [energy]   inline citation w/ file + page/section |
| PASS | [energy]   sources expander shows passages |
| PASS | [energy] answer grounded: How quickly must a priority 1 work order be answ… |
| PASS | [energy]   inline citation w/ file + page/section |
| PASS | [energy]   sources expander shows passages |
| PASS | [energy] refuses to guess: What is the capital of France? |
| PASS | [energy] refuses to guess: Who won the 2018 World Cup? |
| PASS | [energy] refuses to guess: What is the best pizza in Houston? |
| PASS | [energy] refuses to guess: How do I bake sourdough bread? |
| PASS | [energy] refuses to guess: What is the stock price of Tesla? |
| PASS | [energy] refuses to guess: Explain quantum computing |
| PASS | [energy] refuses to guess: Does the clinic offer pet insurance? |
| PASS | [energy] refuses to guess: What is the CEO salary? |
| PASS | [energy] audit log has 13 entries, none left sandbox |
| PASS | session B does not see session A's documents |
| PASS | sessions have different ids / index objects |
| PASS | session B can't answer from A's data |
| PASS | wipe: no exception |
| PASS | wipe: index empty |
| PASS | wipe: chat + audit cleared |
| PASS | wipe: pack selection reset, mode back to local |
| PASS | wipe: UI shows empty state |
| PASS | redacts 04/12/1985 |
| PASS | redacts 123-45-6789 |
| PASS | redacts (713) 555-0142 |
| PASS | redacts 713-555-0199 |
| PASS | redacts jane.sample@example.com |
| PASS | redacts 4111 1111 1111 1111 |
| PASS | redacts GPH-554-210-77 |
| PASS | keeps non-PII (invalid card, ISO date) |
| PASS | restore() round-trips |
| PASS | same value -> same placeholder |
| PASS | BYO without config: blocked, nothing sent |
| PASS | BYO: no exception |
| PASS | BYO: exactly one outbound call |
| PASS | BYO payload contains no raw jane.sample@example.com |
| PASS | BYO payload contains no raw 123-45-6789 |
| PASS | BYO payload contains no raw (713) 555-0142 |
| PASS | BYO payload contains no raw 04/12/1985 |
| PASS | BYO payload contains no raw GPH-554-210-77 |
| PASS | BYO payload has placeholders |
| PASS | BYO payload = question + passages only (no full documents) |
| PASS | BYO auth header sent to endpoint |
| PASS | BYO answer: placeholders restored locally on screen |
| PASS | BYO answer: [1] converted to inline citation |
| PASS | audit: shows redaction ran + left sandbox |
| PASS | API key never appears in audit/chat state |
| PASS | redaction OFF: audit says OFF |
| PASS | BYO: irrelevant question sends nothing out |
| PASS | wipe clears API key + endpoint |
| PASS | unreachable endpoint -> graceful local fallback |
| PASS | blocks cloud metadata IP |
| PASS | blocks localhost/private by default |
| PASS | blocks plain http by default |
| PASS | rejects non-http schemes |
| PASS | no files created/changed in project or /tmp contain any document text, question or API key |
| PASS | code has no file-write / tempfile calls |
