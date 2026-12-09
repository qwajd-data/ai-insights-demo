**Lucid Path Advisory** · AI & Data Advisory, Houston

# Security & Privacy: how the Private AI Assistant protects your data

*Written for business owners, not engineers. Everything here describes what this demo actually does, then how a real deployment for your company would be set up.*

---

## The short version

- Your documents are read **into memory** for the length of your session. They are **not saved** to a database, a disk, or a log.
- Each visitor gets a **private workspace**. Nobody else can see your files, your questions or your answers.
- By default the assistant works **completely offline**. It finds the right passages in your own documents and quotes them. No outside AI service is contacted.
- If you *choose* to connect an AI model (your own key, or your company's private endpoint), only your **question and a few short excerpts** are sent, **with personal details masked first**. You can see exactly what was sent in the audit log.
- A **"Wipe my data"** button erases everything instantly. It also erases itself after you stop using it for a while, or when you close the tab.

---

## 1. What the demo does (and where your data lives)

| Question | Answer |
|---|---|
| Where do uploaded files go? | They are read in memory (RAM) on the app server, turned into small text "passages", and the original file is discarded. Nothing is written to disk by the application. |
| Is anything stored between visits? | No. There is no database, no user accounts, no analytics on your content. When the session ends, the memory is released. |
| Can another visitor see my documents? | No. Each browser session has its own private search index held in that session's state. The only thing shared between visitors is the search *model* (a small program with no data in it). |
| Does the demo "learn" from my documents? | No. Nothing is trained or fine-tuned. Your text is only searched. |
| What leaves the server in default (local) mode? | Nothing. Local mode makes no outbound network calls with your content. |
| How do I erase my data? | Click **Wipe my data**. It clears the documents, the index, the chat, the audit log and any API key. If you walk away, an **idle timer (15 minutes by default)** does it for you, and closing the tab drops the session. |

**Honest caveat for this public demo:** the "sandbox" is a private slice of memory on the host that runs the demo (for example Streamlit Community Cloud). That is fine for fictional sample documents, but for real client files you should use the private deployment described in section 4. Please do not upload real confidential documents to a public demo.

## 2. The two answer modes

**Local / offline (default).** The assistant searches your documents using two techniques, keyword matching and a small language-understanding model that runs on the same server (no outside calls). It then builds an answer by **quoting the best-matching sentences** from your own documents. Every line carries a citation: file name and page or section. If nothing relevant is found, it says so rather than guessing. Because it only quotes your text, it cannot invent facts.

**Bring your own key (optional).** For more natural, summarized answers, you can connect any OpenAI-compatible model: OpenAI, your company's **private Azure OpenAI**, or a model you host yourself. In this mode:

1. Personal details are masked first (see "PII redaction" below).
2. Only the **question and the top few excerpts** are sent. Never the full documents.
3. The key is kept **in session memory only**. It is never written to a file or shown in the audit log.
4. The model is told to answer only from those excerpts and to say "I could not find that" otherwise.
5. If you ask something your documents don't cover, **nothing is sent at all.**

## 3. Safety features you can see in the app

- **"Data stays in your sandbox" panel:** always visible. It shows whether the session is offline or can send data out.
- **Audit log:** for each question it records what was asked, which passages were retrieved, whether redaction ran, and whether anything left the sandbox (and where to). You can download it.
- **PII redaction:** before anything goes to an AI model, emails, phone numbers, Social Security numbers, card numbers (checked with the card checksum), dates of birth and account/member IDs are replaced with labels such as `[EMAIL_1]`. After the model replies, the labels are swapped back **only on your screen**. An optional add-on (Microsoft Presidio) can also mask names and places. Redaction is rules-based, so it is a strong safety net, not a guarantee. Review what you connect to a model.
- **Endpoint guard:** on a public demo, the app refuses to send requests to private network addresses or cloud "metadata" addresses, so a visitor can't point the demo at someone's internal systems.
- **Uploads are limited** by type (PDF, DOCX, TXT, MD, CSV), size (10 MB) and number of files.

## 4. How a production version would run in *your* cloud account

For real client or patient data, the same assistant is deployed inside **your own cloud tenant** (Azure, AWS or Google Cloud), so data never touches shared infrastructure:

| Layer | What we'd set up | Why it matters |
|---|---|---|
| **Private network** | The app runs in a private virtual network (VPC/VNet) with **no public internet route** for data. Staff reach it through your VPN or single sign-on. | Outsiders can't reach the system or the data. |
| **Your own AI model** | A model endpoint **inside your tenant** (for example Azure OpenAI with a private endpoint, AWS Bedrock via a private link, or an open model on your own servers). Contract settings that **disable provider training and retention** on your data. | Your documents are not used to train anyone's model and stay under your agreement. |
| **Encryption** | Data **encrypted in transit** (TLS 1.2+) and **at rest** with keys that **you control** (customer-managed keys). | A stolen disk or intercepted traffic reveals nothing. |
| **Access control** | Sign-in through your identity provider (Microsoft Entra ID, Okta, Google) with **multi-factor authentication** and **role-based access**: staff only see the document collections their role allows (for example HR policies vs. patient records). | The right people see the right documents. |
| **Per-user / per-team isolation** | Separate document collections and search indexes per department or client matter. | Prevents one team's data appearing in another team's answers. |
| **Audit & monitoring** | Every question and every retrieved document logged to **your** logging system (who, when, what). Alerts for unusual activity. | Evidence for HIPAA, legal-privilege and client audits. |
| **Retention & deletion** | Retention rules you set (for example delete indexes after 30 days or when a matter closes), and verified deletion on request. | Meets your data-retention policies. |
| **Backups & recovery** | Encrypted backups inside your tenant, tested restore procedures. | Business continuity. |
| **Secrets management** | Keys and passwords in your cloud's secret vault, never in code. | No credentials lying around. |
| **Vendor access** | We access nothing by default. Any support access is time-limited, approved by you, and logged. | You stay in control. |

### Industry notes (not legal advice)
- **Healthcare clinics:** a deployment handling patient information would need a **Business Associate Agreement (BAA)** with every vendor that touches it (cloud and model provider), minimum-necessary access, and audit trails. This demo uses fictional documents only and is **not HIPAA-compliant as hosted publicly.**
- **Law firms:** client confidentiality and privilege are protected by keeping data inside the firm's tenant, matter-level access control and no provider retention. Check your state bar's guidance on AI tools.
- **Energy services:** often contains customer-confidential and export-controlled information. A private deployment with strict access control and network isolation addresses this. Your security team should review it against contractual requirements.

## 5. What this demo does NOT do

- It does not make a public demo suitable for real confidential data.
- It does not read scanned/image-only PDFs (that needs OCR, an optional add-on).
- Redaction is pattern-based. Unusual formats or names may slip through unless the Presidio add-on is installed.
- The local-mode answer quotes your documents. It does not summarize or reason across many passages the way a large model can.
- Compliance (HIPAA, SOC 2, ISO 27001) is a property of a whole deployment and company, not of this code. A production engagement would include a security review with your team.

*Questions about security? Lucid Path Advisory can walk your IT team through the architecture and provide a written security overview for your vendor review.*
