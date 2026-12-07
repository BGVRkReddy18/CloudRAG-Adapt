# Deploy guide — CloudRAG-Adapt live demo

Follow the steps in order. Each step says how long it should take.
Commands go in the macOS **Terminal**.

---

## Step 1 — Get a Groq API key (5 min)

1. Go to https://console.groq.com and sign up (free, no credit card).
2. Open **API Keys → Create API Key**. Copy the key (it starts with `gsk_`).
3. Optional: open **Settings → Limits** and look at the row for `openai/gpt-oss-20b`.

⚠️ Treat the key like a password. Never paste it into code, chat, or GitHub.

---

## Step 2 — Run the app on your Mac (15–20 min)

**Shortcut:** run `bash ~/Desktop/"claude and nlp project"/CloudRAG-Adapt/run_local.sh`.
It does everything below for you. The first time, it opens your secrets file so you can paste
the Groq key; run the same command again afterwards and the app starts.
The manual steps are kept below in case you want to see what the script does.

Open Terminal and go to the project:

```bash
cd ~/Desktop/"claude and nlp project"/CloudRAG-Adapt
source ../.venv/bin/activate
```

Install the two packages your environment doesn't have yet:

```bash
pip install streamlit psutil
```

Convert the trained classifier into the small JSON file the app uses (one time):

```bash
python scripts/export_classifier.py
```

You should see `OK - JSON classifier matches the original.`

Create your secrets file and add the key:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
open -e .streamlit/secrets.toml
```

In the editor, replace `paste-your-groq-key-here` with your real key, then save and close.

Start the app:

```bash
streamlit run webapp/streamlit_app.py
```

Your browser opens the app. Try these:

- [ ] Click **🎲 Random example** a few times and press **Ask**.
- [ ] Ask a simple one: *What is the capital of Japan?* → should go **Direct**.
- [ ] Switch to **Compare** mode and ask a multi-hop example.
- [ ] Look at the bottom of the left sidebar: **App memory: ___ MB**. Note this number after
      you've run a Medium or Heavy question (that's when every model is loaded).
      Under ~1,800 MB is safe for Streamlit Community Cloud.

Stop the app with `Ctrl + C` in Terminal.

---

## Step 3 — Push to GitHub (5 min)

Your project already pushes to `https://github.com/BGVRkReddy18/CloudRAG-Adapt`.
Make sure that repository is **Public** (GitHub → repo → Settings → General → Danger Zone → Change visibility),
because free Streamlit hosting is for public apps.

```bash
git status                     # .streamlit/secrets.toml must NOT be listed
git add -A
git commit -m "Live demo: adaptive RAG app with Groq, compare mode, deploy files"
git push
```

If `git status` shows `secrets.toml`, stop and tell me before committing.

---

## Step 4 — Deploy on Streamlit Community Cloud (10 min + build time)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - Repository: `BGVRkReddy18/CloudRAG-Adapt`
   - Branch: `main`
   - Main file path: `webapp/streamlit_app.py`
   - App URL: choose something like `cloudrag-adapt`
4. Open **Advanced settings**:
   - Python version: **3.12**
   - Secrets: paste the same three lines from your local `secrets.toml`
5. Click **Deploy**. The first build installs PyTorch and other packages and can take 5–10 minutes.
6. When it opens, ask one simple and one multi-hop question to check it works.
7. Copy the app link into the top of `README.md`, then `git commit` and `git push` again.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| "GROQ_API_KEY is not set" | Secrets missing. Local: check `.streamlit/secrets.toml`. Cloud: App → Settings → Secrets. |
| "The free LLM quota is busy" | You hit Groq's per-minute limit. Wait a minute. |
| Groq error 404 / model not found | Groq changed its models. Check https://console.groq.com/docs/models and update `LLM_MODEL` in secrets. |
| "This app has gone over its resource limits" | Memory too high. Tell me the App memory number from Step 2 and I'll slim the app down. |
| Build fails on Cloud | Open **Manage app → Logs**, copy the last red lines, and send them to me. |
| App shows "Zzz… this app has gone to sleep" | Normal after 12 hours without visitors. Click the button to wake it (takes ~1 min). |
