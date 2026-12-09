# Deploy to Streamlit Community Cloud (free)

Target repo: **`Qwajd98/ai-insights-demo`** · branch `main` · main file `streamlit_app.py` · Python 3.12.
This folder is a ready-to-push git repo (one commit on `main`).

## 1. Push to GitHub

The existing `ai-insights-demo` repo may already contain the older single-demo app. Check first:

```bash
gh repo view Qwajd98/ai-insights-demo        # does it exist? what is in it?
```

**Option A: repo does not exist yet (or is empty)**

```bash
cd lucidpath-demos
gh auth login                                 # once
gh repo create Qwajd98/ai-insights-demo --public --source=. --remote=origin --push
```

**Option B: repo already exists with old content** (this replaces it with the merged app, so be sure that is what you want)

```bash
cd lucidpath-demos
git remote add origin https://github.com/Qwajd98/ai-insights-demo.git
git push --force-with-lease -u origin main    # overwrites the remote main with this single commit
```

Safer alternative: push to a new repo name (e.g. `lucidpath-demos`) instead and point Streamlit at that.

Alternatively import from the bundle on another machine:
`git clone lucidpath-demos.bundle lucidpath-demos && cd lucidpath-demos && git remote add origin <url> && git push -u origin main`.

## 2. Create the app

1. https://share.streamlit.io → sign in with GitHub → **Create app** → **Deploy a public app from GitHub**.
2. Repository `Qwajd98/ai-insights-demo`, Branch `main`, Main file path `streamlit_app.py`.
3. Optional custom URL, for example `lucidpath-demos` → `https://lucidpath-demos.streamlit.app`.
4. **Advanced settings → Python version 3.12** → Save → **Deploy**. The first build installs `requirements.txt` (about 3 to 6 minutes; onnxruntime and scipy are the big wheels).
5. If you already have an app on this repo from the older version, open its **⋮ → Settings → General** and change *Main file path* to `streamlit_app.py`, then reboot.

## 3. Optional secrets (leave unset for public links)

App → **⋮ → Settings → Secrets**:

```toml
OPENAI_API_KEY = "sk-..."      # report demo then offers an LLM-written narrative; every visitor would spend your credit
OPENAI_MODEL = "gpt-4o-mini"
```

Without them everything runs fully offline.

## 4. Operate

* Push to `main` and Streamlit redeploys automatically.
* Idle apps sleep; the next visitor clicks "Yes, get this app back up" (about 30 s). Open it yourself before a call.
* Memory: about 1 GB limit. The assistant's embedding model plus the other pages used about 590 MB in testing. If the host runs out, set the env var `PA_DISABLE_EMBEDDINGS=1` (Settings → Secrets: `PA_DISABLE_EMBEDDINGS = "1"` also works because secrets are exported as env vars) to use keyword retrieval.
* Troubleshooting: **Manage app → logs**. `ModuleNotFoundError` = missing line in `requirements.txt`. Sample dropdown errors = a `data/` folder was not committed.

## 5. 60-second scripts

Per-demo read-aloud scripts are in `docs/`: `walkthrough-report.md`, `walkthrough-ml.md`, `walkthrough-assistant.md`.

Public demo links are for synthetic or non-sensitive data only.
