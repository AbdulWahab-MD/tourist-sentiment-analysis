# Production Deployment Guide

## 1. Existing Stack & Hosting Compatibility

Your website is a **Python Flask** application (`app.py`) with **Jinja2** templates, vanilla JS/CSS frontend, and a **PyTorch + Hugging Face Transformers** inference engine (`clapAI/roberta-base-multilingual-sentiment`, 278M parameters, ~1.1 GB RAM in fp32 on CPU + ~1.5–2.5 GB Python/PyTorch dependencies).

### Why Vercel and Netlify are NOT compatible as-is
* **Netlify**: Designed for static sites and short-lived JS/Go serverless functions; it cannot run a persistent Python Flask + PyTorch server.
* **Vercel**: Python serverless functions have a strict **250 MB** uncompressed bundle limit and short timeouts, which cannot package `torch`, `transformers`, `pandas`, `scikit-learn`, and model weights, nor keep the transformer loaded in RAM.
* **Render Free Tier**: Only provides **512 MB RAM**, which is insufficient for loading `clapAI/roberta-base-multilingual-sentiment` locally in memory.

### Recommended Free Long-Term Platform: **Hugging Face Spaces (Docker SDK)**
* **Free CPU Basic Tier**: **2 vCPU, 16 GB RAM, 50 GB disk** — completely free with no credit card required.
* **Permanent Public HTTPS URL**: `https://<your-username>-tourist-sentiment-analysis.hf.space` (accessible worldwide on Android, iPhone, laptops, and desktops without logging in).
* **Full Compatibility**: Runs the exact existing Flask + Gunicorn + PyTorch + XLM-RoBERTa application inside `Dockerfile` with zero redesign.

---

## 2. Production Preparation Included in This Repo

* `wsgi.py` — Gunicorn WSGI entry point (`wsgi:app`).
* `app.py` — Added `ProxyFix` for HTTPS reverse proxies and `HOST`/`PORT` environment variable support.
* `Dockerfile` — Builds Python 3.11 + CPU PyTorch + Flask + Gunicorn (`1 worker, 4 threads`) as non-root UID `1000` on port `7860`.
* `requirements-prod.txt` — Adds `gunicorn` to `requirements.txt`.
* `.dockerignore` & `.gitignore` — Excludes `venv/`, local predictions, and temporary uploads.
* `static/css/style.css` & `templates/dashboard.html` — Responsive mobile adjustments (full-width filter inputs on `<640px`, 16px form font-size to prevent iOS Safari auto-zoom, touch-friendly mobile nav, `overflow-x: clip` to prevent horizontal scrolling).

---

## 3. Deploy to a Permanent Public HTTPS URL (Hugging Face Spaces)

1. Create a free account at **https://huggingface.co/join** (or sign in).
2. Go to **https://huggingface.co/new-space** and create a Space:
   * **Space name**: `tourist-sentiment-analysis`
   * **License**: `mit` (or your choice)
   * **Select the Space SDK**: **Docker** → **Blank**
   * **Space hardware**: **CPU basic (2 vCPU · 16 GB) · FREE**
   * **Visibility**: **Public** (visitors can access without logging in)
3. Add the required Space metadata header to the top of `README.md` in your Space (or create it in the Space repo):
   ```yaml
   ---
   title: Tourist Sentiment Analysis
   emoji: 🌍
   colorFrom: blue
   colorTo: green
   sdk: docker
   app_port: 7860
   ---
   ```
4. Push this project folder to your Space's Git repository:
   ```powershell
   cd "C:\Users\aw916\Downloads\tourist-sentiment-analysis (1)\tourist-sentiment-analysis"
   git init
   git add .
   git commit -m "Prepare Tourist Sentiment Analysis for production"
   git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/tourist-sentiment-analysis
   git push -u space main
   ```
   *(When prompted for password, paste a Hugging Face Access Token with `write` permission from https://huggingface.co/settings/tokens.)*
5. Wait ~3–5 minutes for the Docker build to finish. Your permanent public HTTPS URL will be:
   * Direct web app URL (best for mobile/laptop/sharing): `https://<YOUR_USERNAME>-tourist-sentiment-analysis.hf.space`
   * Space page URL: `https://huggingface.co/spaces/<YOUR_USERNAME>/tourist-sentiment-analysis`

---

## 4. Verify the Deployed Public URL

Once live, test on desktop, Android, and iPhone:
1. Open `https://<YOUR_USERNAME>-tourist-sentiment-analysis.hf.space/` — verify Home loads and footer pill changes from *Loading multilingual model…* to *Ready · roberta-base-multilingual-sentiment*.
2. Check `https://<YOUR_USERNAME>-tourist-sentiment-analysis.hf.space/api/health` — should return JSON with `"status": "ok"` and `"model_ready": true`.
3. Open `/analyze` and submit a review (e.g. English, Spanish, Hindi, Japanese).
4. Open `/dashboard`, `/dataset`, and `/about` in both portrait phone view and desktop view.

---

## 5. How to Update the Website Without Changing the Public URL

Because your public URL is tied permanently to the Space name:
1. Edit your files locally (templates, CSS, `app.py`, etc.).
2. Test locally (`python app.py` and `python -m pytest -q`).
3. Commit and push to the **same** remote:
   ```powershell
   git add .
   git commit -m "Describe your update"
   git push space main
   ```
4. Hugging Face Spaces automatically rebuilds the container and updates the **exact same HTTPS URL** with zero URL change.
