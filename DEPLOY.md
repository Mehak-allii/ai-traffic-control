# Deploy on Streamlit Community Cloud (about 10 minutes)

1. **Put the project on GitHub**
   - Create a new **public** repository on github.com (e.g. `ai-traffic-signal`).
   - Upload the whole `traffic_ai` folder contents (drag and drop in the browser works,
     or `git init && git add . && git commit -m "AI traffic signal" && git push`).
   - Make sure `app.py`, `requirements.txt`, `config.py`, and the folders
     `app/ controllers/ env/ prediction/ search_opt/ models/ data/ results/ scenarios/ .streamlit/` are in the repo root.

2. **Create the app**
   - Go to https://share.streamlit.io and sign in with GitHub.
   - Click **Create app → Deploy a public app from GitHub**.
   - Repository: your repo · Branch: `main` · Main file path: `app.py`.
   - Open **Advanced settings** and choose **Python 3.12**.
   - Click **Deploy**. The first build takes 5–10 minutes (it installs SUMO and PyTorch).

3. **Check it**
   - Press **Run simulation** on the 4-way layout, then open every tab.
   - Copy the `https://<name>.streamlit.app` link into the report and the slides.

**If the build fails:** open "Manage app → Logs". The usual causes are a missing folder
(re-upload it) or the Python version (set 3.12 in Advanced settings and reboot).
Running locally is unchanged: `pip install -r requirements.txt` then `streamlit run app.py`.

## Run the tests
```
python -m pytest tests -q            # 102 automated tests
python -m tests.make_evidence        # writes results/test_evidence.md, test_cases.csv, test_summary.csv
```
