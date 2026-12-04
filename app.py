"""
Lendora AI - Loan Approval Prediction System
--------------------------------------------
A Flask web app that serves a trained scikit-learn model (decision.pkl).

Run:   pip install -r requirements.txt
       python app.py          ->  http://127.0.0.1:5000

Keep decision.pkl in the same folder as this file.
The model itself and its prediction logic are used exactly as trained.
"""
import csv
import io
import json
import os
import pickle
import threading
import warnings
from datetime import datetime

import pandas as pd
from flask import Flask, Response, jsonify, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "decision.pkl")
HISTORY_PATH = os.path.join(BASE_DIR, "history.csv")

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as fh:
    model = pickle.load(fh)

DEFAULT_FEATURES = [
    "person_age", "person_gender", "person_education", "person_income",
    "person_emp_exp", "person_home_ownership", "loan_amnt", "loan_intent",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
    "credit_score", "previous_loan_defaults_on_file",
]
FEATURES = list(getattr(model, "feature_names_in_", DEFAULT_FEATURES))

# The model was trained on label-encoded categories (alphabetical order, the
# default of sklearn's LabelEncoder). The app shows readable labels and
# converts them to those codes. If your training notebook used a different
# order, change the numbers here - nothing else needs to be touched.
CATEGORICAL = {
    "person_gender": {"Female": 0, "Male": 1},
    "person_education": {"Associate": 0, "Bachelor": 1, "Doctorate": 2,
                         "High School": 3, "Master": 4},
    "person_home_ownership": {"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3},
    "loan_intent": {"Debt Consolidation": 0, "Education": 1,
                    "Home Improvement": 2, "Medical": 3, "Personal": 4,
                    "Venture": 5},
    "previous_loan_defaults_on_file": {"No": 0, "Yes": 1},
}

# name: (min, max)
NUMERIC = {
    "person_age": (18, 100),
    "person_income": (1000, 10_000_000),
    "person_emp_exp": (0, 60),
    "loan_amnt": (100, 5_000_000),
    "loan_int_rate": (1, 40),
    "cb_person_cred_hist_length": (0, 60),
    "credit_score": (300, 850),
}

FEATURE_LABELS = {
    "person_age": "Age", "person_gender": "Gender",
    "person_education": "Education", "person_income": "Annual income",
    "person_emp_exp": "Work experience", "person_home_ownership": "Home ownership",
    "loan_amnt": "Loan amount", "loan_intent": "Loan purpose",
    "loan_int_rate": "Interest rate", "loan_percent_income": "Loan vs. income",
    "cb_person_cred_hist_length": "Credit history", "credit_score": "Credit score",
    "previous_loan_defaults_on_file": "Previous default",
}

# --------------------------------------------------------------------------
# History (persisted to history.csv so analytics survive restarts)
# --------------------------------------------------------------------------
HISTORY_COLS = [
    "timestamp", "age", "gender", "education", "income", "work_experience",
    "home_ownership", "loan_amount", "loan_purpose", "interest_rate",
    "loan_percent_income", "credit_history_years", "credit_score",
    "previous_default", "result", "confidence",
]
_lock = threading.Lock()


def load_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_history(rows):
    with open(HISTORY_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLS)
        writer.writeheader()
        writer.writerows(rows)


HISTORY = load_history()

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
class ValidationError(Exception):
    pass


def build_row(data):
    """Validate the form and convert it to the model's numeric feature row."""
    row = {}
    for col, mapping in CATEGORICAL.items():
        value = data.get(col)
        if value not in mapping:
            raise ValidationError(f"Please choose a value for {FEATURE_LABELS[col].lower()}.")
        row[col] = mapping[value]
    for col, (lo, hi) in NUMERIC.items():
        try:
            number = float(data.get(col))
        except (TypeError, ValueError):
            raise ValidationError(f"Enter a number for {FEATURE_LABELS[col].lower()}.")
        if not lo <= number <= hi:
            raise ValidationError(f"{FEATURE_LABELS[col]} must be between {lo:,} and {hi:,}.")
        row[col] = number
    if row["person_emp_exp"] > row["person_age"] - 14:
        raise ValidationError("Work experience looks too long for that age. Please check both values.")
    # Same derived feature the model was trained with (loan / income, 2 decimals)
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    return row


def run_model(row):
    X = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
    pred = int(model.predict(X)[0])
    p_approved = confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
        p_approved = float(proba[classes.index(1)])
        confidence = float(max(proba))
    return pred, p_approved, confidence


def advice(data, row, approved):
    if approved:
        return [
            "Lenders still verify income, identity and documents before the final decision.",
            "Compare interest rates from more than one lender before you sign.",
        ]
    tips = []
    if data["previous_loan_defaults_on_file"] == "Yes":
        tips.append("A previous loan default on file is the single biggest factor in this model.")
    tips.append("Income, interest rate and the loan-to-income ratio also carry heavy weight. "
                "Try a different loan amount or purpose and check again.")
    return tips


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
app = Flask(__name__)


def client_config():
    importances = []
    if hasattr(model, "feature_importances_"):
        pairs = sorted(zip(FEATURES, model.feature_importances_), key=lambda p: -p[1])
        importances = [{"name": FEATURE_LABELS.get(n, n), "value": round(float(v), 4)} for n, v in pairs]
    return {
        "options": {k: list(v.keys()) for k, v in CATEGORICAL.items()},
        "importances": importances,
        "facts": {
            "features": len(FEATURES),
            "leaves": int(model.get_n_leaves()) if hasattr(model, "get_n_leaves") else 0,
            "depth": int(model.get_depth()) if hasattr(model, "get_depth") else 0,
            "model": type(model).__name__,
        },
    }


@app.get("/")
def index():
    html = PAGE.replace("__CONFIG__", json.dumps(client_config()))
    return Response(html, mimetype="text/html")


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        row = build_row(data)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    pred, p_approved, confidence = run_model(row)
    approved = pred == 1
    pure = confidence is not None and confidence >= 0.999

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "age": int(row["person_age"]), "gender": data["person_gender"],
        "education": data["person_education"], "income": round(row["person_income"]),
        "work_experience": int(row["person_emp_exp"]),
        "home_ownership": data["person_home_ownership"],
        "loan_amount": round(row["loan_amnt"]), "loan_purpose": data["loan_intent"],
        "interest_rate": round(row["loan_int_rate"], 2),
        "loan_percent_income": row["loan_percent_income"],
        "credit_history_years": int(row["cb_person_cred_hist_length"]),
        "credit_score": int(row["credit_score"]),
        "previous_default": data["previous_loan_defaults_on_file"],
        "result": "Approved" if approved else "Rejected",
        "confidence": "" if confidence is None else round(confidence, 4),
    }
    with _lock:
        HISTORY.append(record)
        save_history(HISTORY)

    if approved:
        headline = "Congratulations, this looks approvable."
        message = ("Based on the details you shared, Lendora AI predicts that this loan "
                   "application is likely to be approved. Your profile matches applications "
                   "that were approved before.")
    else:
        headline = "This application is unlikely to be approved."
        message = ("Based on the details you shared, Lendora AI predicts that this loan "
                   "application is likely to be rejected right now. This is an estimate, not a "
                   "final decision. Small changes to the loan or your credit profile can change the outcome.")

    return jsonify({
        "status": record["result"],
        "approved": approved,
        "headline": headline,
        "message": message,
        "tips": advice(data, row, approved),
        "probability_approved": p_approved,
        "confidence": confidence,
        "clear_cut": pure,
        "loan_percent_income": row["loan_percent_income"],
    })


@app.get("/api/stats")
def api_stats():
    with _lock:
        rows = list(HISTORY)
    total = len(rows)
    approved = sum(r["result"] == "Approved" for r in rows)
    by_purpose = {}
    for r in rows:
        d = by_purpose.setdefault(r["loan_purpose"], {"Approved": 0, "Rejected": 0})
        d[r["result"]] += 1
    trend, running = [], 0
    for i, r in enumerate(rows[-40:], 1):
        running += r["result"] == "Approved"
        trend.append({"n": i, "rate": round(running / i * 100, 1)})
    return jsonify({
        "total": total, "approved": approved, "rejected": total - approved,
        "rate": round(approved / total * 100, 1) if total else 0,
        "by_purpose": by_purpose, "trend": trend,
    })


@app.get("/api/history")
def api_history():
    with _lock:
        rows = list(HISTORY)
    return jsonify(list(reversed(rows[-100:])))


@app.delete("/api/history")
def api_clear():
    with _lock:
        HISTORY.clear()
        save_history(HISTORY)
    return jsonify({"ok": True})


@app.get("/export.csv")
def export_csv():
    with _lock:
        rows = list(HISTORY)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=HISTORY_COLS)
    writer.writeheader()
    writer.writerows(rows)
    name = f"lendora_applications_{datetime.now():%Y%m%d_%H%M}.csv"
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


# --------------------------------------------------------------------------
# Front end (single page)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lendora AI | Loan Approval Prediction</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<style>
:root{--primary:#A6C8E2;--bg:#F4F0E2;--secondary:#385875;--card:#FFFFFF;--text:#243746;
--muted:#5d7283;--line:rgba(56,88,117,.17);--glass:rgba(255,255,255,.7);--accent:#385875;--on-accent:#fff;
--good:#4f8a73;--bad:#b0625b;--shadow:0 22px 50px -26px rgba(36,55,70,.45);
--display:'Bricolage Grotesque','Segoe UI',system-ui,sans-serif;--body:'Figtree','Segoe UI',system-ui,sans-serif}
[data-theme=dark]{--bg:#131f29;--card:#1d2e3b;--text:#e8eef3;--muted:#97aab9;--line:rgba(166,200,226,.2);
--glass:rgba(29,46,59,.68);--accent:#A6C8E2;--on-accent:#131f29;--shadow:0 22px 50px -26px rgba(0,0,0,.8)}
*{box-sizing:border-box;margin:0}
html{scroll-behavior:smooth}
body{font-family:var(--body);background:var(--bg);color:var(--text);line-height:1.55;min-height:100vh;overflow-x:hidden;transition:background .5s,color .5s}
h1,h2,h3{font-family:var(--display);letter-spacing:-.02em;line-height:1.08}
a{color:inherit;text-decoration:none}
button{font:inherit;color:inherit;cursor:pointer}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:8px}

/* ambient background */
.bg{position:fixed;inset:0;z-index:-1;overflow:hidden;
background:radial-gradient(900px 600px at 85% -10%,rgba(166,200,226,.55),transparent 60%),
radial-gradient(700px 520px at -10% 40%,rgba(166,200,226,.32),transparent 60%),var(--bg)}
[data-theme=dark] .bg{background:radial-gradient(900px 600px at 85% -10%,rgba(56,88,117,.55),transparent 60%),
radial-gradient(700px 520px at -10% 40%,rgba(56,88,117,.35),transparent 60%),var(--bg)}
.shape{position:absolute;opacity:.55;animation:drift 18s ease-in-out infinite alternate}
.s-circle{border-radius:50%;background:var(--primary)}
.s-ring{border-radius:50%;border:3px solid var(--secondary);opacity:.25}
.s-square{border-radius:18%;background:var(--secondary);opacity:.14;transform:rotate(18deg)}
.s-tri{background:var(--primary);clip-path:polygon(50% 0,100% 100%,0 100%)}
.s-plus{background:var(--secondary);opacity:.2;clip-path:polygon(35% 0,65% 0,65% 35%,100% 35%,100% 65%,65% 65%,65% 100%,35% 100%,35% 65%,0 65%,0 35%,35% 35%)}
@keyframes drift{from{transform:translate3d(0,0,0) rotate(0)}to{transform:translate3d(26px,-48px,0) rotate(40deg)}}

/* floating nav */
.nav{position:fixed;top:14px;left:50%;transform:translateX(-50%);width:min(1120px,94vw);z-index:50;display:flex;align-items:center;gap:18px;
padding:9px 12px 9px 16px;border-radius:999px;background:var(--glass);backdrop-filter:blur(18px) saturate(1.3);-webkit-backdrop-filter:blur(18px) saturate(1.3);
border:1px solid var(--line);box-shadow:var(--shadow)}
.brand{display:flex;align-items:center;gap:10px;font-family:var(--display);font-weight:800;font-size:1.3rem;letter-spacing:-.03em}
.brand svg{width:36px;height:36px;transition:transform .6s cubic-bezier(.2,1.4,.4,1)}
.brand:hover svg{transform:rotate(-12deg) scale(1.08)}
.brand b{font-weight:700;font-size:.62rem;background:var(--accent);color:var(--on-accent);padding:2px 7px;border-radius:999px;margin-left:-3px;animation:pop 3.6s ease-in-out infinite}
@keyframes pop{0%,86%,100%{transform:scale(1)}92%{transform:scale(1.25) rotate(-6deg)}}
.links{display:flex;gap:4px;margin-left:auto}
.links a{padding:8px 16px;border-radius:999px;font-weight:500;font-size:.95rem;color:var(--muted);transition:background .25s,color .25s}
.links a:hover{color:var(--text);background:var(--line)}
.links a.active{background:var(--accent);color:var(--on-accent)}
.icon-btn{width:40px;height:40px;border-radius:50%;border:1px solid var(--line);background:transparent;display:grid;place-items:center;transition:transform .3s,background .3s}
.icon-btn:hover{background:var(--line);transform:rotate(18deg)}
.icon-btn:active{transform:scale(.9)}
.icon-btn svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.sun{display:none}[data-theme=dark] .sun{display:block}[data-theme=dark] .moon{display:none}
.burger{display:none}

/* views & transitions */
main{padding:112px 0 40px}
.wrap{width:min(1120px,92vw);margin:0 auto}
.view{display:none}
.view.active{display:block;animation:viewIn .55s cubic-bezier(.2,.8,.2,1)}
@keyframes viewIn{from{opacity:0;transform:translateY(16px) scale(.995);filter:blur(4px)}to{opacity:1;transform:none;filter:none}}

/* cards, buttons */
.card{background:var(--glass);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border:1px solid var(--line);border-radius:26px;box-shadow:var(--shadow);padding:28px}
[data-theme=light] .card{background:rgba(255,255,255,.78)}
.btn{position:relative;overflow:hidden;display:inline-flex;align-items:center;gap:10px;border:0;border-radius:999px;padding:15px 28px;font-weight:600;font-size:1rem;
background:var(--accent);color:var(--on-accent);box-shadow:0 14px 28px -14px var(--accent);transition:transform .25s,box-shadow .25s}
.btn::after{content:"";position:absolute;inset:0;background:linear-gradient(105deg,transparent 35%,rgba(255,255,255,.35) 50%,transparent 65%);transform:translateX(-120%);transition:transform .7s}
.btn:hover{transform:translateY(-3px);box-shadow:0 20px 32px -14px var(--accent)}
.btn:hover::after{transform:translateX(120%)}
.btn:active{transform:translateY(0) scale(.97)}
.btn svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round;transition:transform .3s}
.btn:hover svg{transform:translateX(4px)}
.btn.ghost{background:transparent;color:var(--text);border:1.5px solid var(--line);box-shadow:none}
.btn.ghost:hover{background:var(--line)}
.btn.small{padding:10px 18px;font-size:.9rem}

/* hero */
.hero{display:grid;grid-template-columns:1.08fr .92fr;gap:40px;align-items:center;min-height:calc(100vh - 150px)}
.hero h1{font-size:clamp(2.7rem,6.4vw,5rem);font-weight:800}
.hero h1 .w{display:inline-block;overflow:hidden;vertical-align:top;padding-bottom:.08em;margin-right:.22em}
.hero h1 .w i{display:inline-block;font-style:normal;transform:translateY(110%);animation:rise .9s cubic-bezier(.2,.9,.2,1) forwards;animation-delay:calc(var(--i)*.11s + .15s)}
@keyframes rise{to{transform:none}}
.hero h1 .w.hl i{color:var(--accent)}
.sub{margin:22px 0 14px;font-size:1.18rem;color:var(--muted);max-width:30em;opacity:0;animation:fade .8s .9s forwards}
.reading{display:flex;align-items:center;gap:10px;font-size:.95rem;color:var(--muted);margin-bottom:28px;opacity:0;animation:fade .8s 1.1s forwards}
.reading b{color:var(--text);font-weight:600;display:inline-block;min-width:11em;transition:opacity .3s,transform .3s}
.reading b.out{opacity:0;transform:translateY(-6px)}
.pulse{width:10px;height:10px;border-radius:50%;background:var(--good);box-shadow:0 0 0 0 rgba(79,138,115,.5);animation:ping 1.8s infinite}
@keyframes ping{70%{box-shadow:0 0 0 12px rgba(79,138,115,0)}100%{box-shadow:0 0 0 0 rgba(79,138,115,0)}}
.cta{display:flex;gap:12px;flex-wrap:wrap;opacity:0;animation:fade .8s 1.25s forwards}
@keyframes fade{to{opacity:1}}
.stats{display:flex;gap:34px;margin-top:44px;opacity:0;animation:fade .8s 1.45s forwards;flex-wrap:wrap}
.stat strong{display:block;font-family:var(--display);font-size:2.2rem;font-weight:800;line-height:1}
.stat span{font-size:.88rem;color:var(--muted)}

/* hero scene */
.scene{position:relative;height:470px;opacity:0;animation:fade 1s .6s forwards}
.scene-main{position:absolute;inset:30px 40px 40px 10px;padding:24px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px}
.scene-main .cap{position:absolute;top:16px;left:20px;font-size:.78rem;color:var(--muted);display:flex;gap:8px;align-items:center}
.gauge{width:190px;height:190px;transform:rotate(-90deg)}
.g-track{fill:none;stroke:var(--line);stroke-width:10}
.g-val{fill:none;stroke:var(--accent);stroke-width:10;stroke-linecap:round;stroke-dasharray:314;stroke-dashoffset:314;transition:stroke-dashoffset 1.6s cubic-bezier(.3,.9,.3,1)}
.gauge-txt{position:absolute;top:92px;text-align:center}
.gauge-txt b{font-family:var(--display);font-size:2.4rem;display:block;line-height:1}
.gauge-txt span{font-size:.8rem;color:var(--muted)}
.bars{display:flex;gap:9px;align-items:flex-end;height:64px;margin-top:10px}
.bars i{width:22px;border-radius:7px 7px 3px 3px;background:var(--primary);height:var(--h);transform-origin:bottom;animation:grow 2.6s ease-in-out infinite alternate;animation-delay:var(--d)}
.bars i:nth-child(odd){background:var(--accent);opacity:.85}
@keyframes grow{from{transform:scaleY(.45)}to{transform:scaleY(1)}}
.coin{position:absolute;width:58px;height:58px;border-radius:50%;display:grid;place-items:center;font-family:var(--display);font-weight:800;font-size:1.5rem;color:var(--secondary);
background:radial-gradient(circle at 30% 28%,#fff,var(--primary) 65%);border:3px solid rgba(56,88,117,.35);box-shadow:var(--shadow);animation:bob 5s ease-in-out infinite}
.coin.c1{top:0;right:20px}.coin.c2{bottom:6px;left:0;width:44px;height:44px;font-size:1.1rem;animation-delay:-2s}
@keyframes bob{50%{transform:translateY(-16px) rotate(8deg)}}
.tag{position:absolute;padding:10px 16px;border-radius:16px;font-size:.85rem;font-weight:600;display:flex;gap:8px;align-items:center;background:var(--card);border:1px solid var(--line);box-shadow:var(--shadow);animation:bob 6s ease-in-out infinite}
.tag svg{width:18px;height:18px;fill:none;stroke:var(--accent);stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.tag.t1{top:96px;right:0;animation-delay:-1s}.tag.t2{bottom:70px;right:6px;animation-delay:-3s}

/* sections */
.page-head{margin-bottom:30px;max-width:40em}
.page-head h2{font-size:clamp(2rem,4.4vw,3.1rem);font-weight:800}
.page-head p{color:var(--muted);margin-top:10px;font-size:1.05rem}

/* form */
.progress{height:8px;border-radius:99px;background:var(--line);overflow:hidden;margin-bottom:8px}
.progress i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--primary),var(--accent));transition:width .6s cubic-bezier(.2,.9,.2,1)}
.p-meta{display:flex;justify-content:space-between;font-size:.85rem;color:var(--muted);margin-bottom:22px}
.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:22px}
.sec h3{font-size:1.35rem;margin-bottom:4px}
.sec .hint{color:var(--muted);font-size:.9rem;margin-bottom:20px}
.field{margin-bottom:22px}.field:last-child{margin-bottom:0}
.flabel{display:flex;justify-content:space-between;align-items:center;margin-bottom:9px;font-weight:600;font-size:.95rem;gap:10px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{position:relative}
.chip input{position:absolute;opacity:0;inset:0;cursor:pointer}
.chip span{display:block;padding:9px 16px;border:1.5px solid var(--line);border-radius:999px;font-size:.92rem;transition:all .25s cubic-bezier(.3,1.5,.5,1);background:transparent}
.chip:hover span{border-color:var(--accent);transform:translateY(-2px)}
.chip input:checked+span{background:var(--accent);color:var(--on-accent);border-color:var(--accent);transform:scale(1.05)}
.chip input:focus-visible+span{outline:2px solid var(--accent);outline-offset:2px}
.money{display:flex;align-items:center;border:1.5px solid var(--line);border-radius:14px;padding:0 14px;background:var(--card);transition:border-color .25s,box-shadow .25s}
.money:focus-within,.numbox:focus-within{border-color:var(--accent);box-shadow:0 0 0 4px rgba(166,200,226,.35)}
.money span{color:var(--muted);font-weight:600;margin-right:6px}
.money input{flex:1;border:0;background:transparent;padding:13px 0;font:inherit;color:var(--text);outline:0;min-width:0}
.numbox{display:flex;align-items:center;gap:4px;border:1.5px solid var(--line);border-radius:10px;padding:2px 10px;background:var(--card);font-weight:600}
.numbox input{width:68px;border:0;background:transparent;font:inherit;color:var(--text);text-align:right;outline:0;padding:4px 0}
.numbox em{font-style:normal;color:var(--muted);font-size:.8rem;font-weight:500}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:8px;border-radius:99px;outline:0;
background:linear-gradient(90deg,var(--accent) var(--p,50%),var(--line) var(--p,50%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:24px;height:24px;border-radius:50%;background:var(--card);border:4px solid var(--accent);box-shadow:0 4px 10px rgba(0,0,0,.2);transition:transform .2s}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:var(--card);border:4px solid var(--accent)}
input[type=range]:hover::-webkit-slider-thumb{transform:scale(1.2)}
.ratio{margin-top:12px;font-size:.88rem;color:var(--muted)}
.ratio .rb{height:6px;border-radius:99px;background:var(--line);margin-top:6px;overflow:hidden}
.ratio .rb i{display:block;height:100%;width:0;background:var(--accent);transition:width .5s,background .3s}
.form-actions{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-top:26px}
.form-actions .grow{flex:1}
.note{font-size:.85rem;color:var(--muted)}
.err{margin-top:18px;padding:12px 16px;border-radius:14px;background:rgba(176,98,91,.14);color:var(--bad);font-weight:500;display:none}
.err.show{display:block;animation:shake .45s}
@keyframes shake{20%,60%{transform:translateX(-7px)}40%,80%{transform:translateX(7px)}}

/* loader */
.loader{position:fixed;inset:0;z-index:90;display:none;place-items:center;background:rgba(244,240,226,.78);backdrop-filter:blur(10px)}
[data-theme=dark] .loader{background:rgba(19,31,41,.8)}
.loader.show{display:grid;animation:fade .3s}
.loader-box{text-align:center}
.stack{position:relative;width:110px;height:120px;margin:0 auto 22px}
.stack i{position:absolute;left:10px;width:90px;height:22px;border-radius:50%;background:var(--primary);border:3px solid var(--secondary);opacity:0;animation:drop 1.6s infinite}
.stack i:nth-child(1){bottom:0}.stack i:nth-child(2){bottom:20px;animation-delay:.25s}.stack i:nth-child(3){bottom:40px;animation-delay:.5s}
.stack i:nth-child(4){bottom:60px;animation-delay:.75s;background:var(--accent)}
@keyframes drop{0%{transform:translateY(-70px);opacity:0}25%{opacity:1}45%,80%{transform:none;opacity:1}100%{opacity:0}}
.loader p{font-family:var(--display);font-size:1.3rem;font-weight:700}
.loader small{color:var(--muted)}

/* result */
.result{display:none;text-align:center;position:relative;overflow:hidden;padding:44px 28px}
.result.show{display:block;animation:viewIn .6s}
.stamp{width:150px;height:150px;margin:0 auto 18px;border-radius:50%;display:grid;place-items:center;border:6px double currentColor;animation:slam .75s cubic-bezier(.2,.9,.3,1.2) both}
.stamp svg{width:70px;height:70px;fill:none;stroke:currentColor;stroke-width:5;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:90;stroke-dashoffset:90;animation:draw .7s .45s forwards}
@keyframes slam{0%{transform:scale(2.6) rotate(-20deg);opacity:0}60%{transform:scale(.92) rotate(-7deg);opacity:1}100%{transform:scale(1) rotate(-6deg)}}
@keyframes draw{to{stroke-dashoffset:0}}
.result.ok .stamp,.result.ok .status{color:var(--good)}
.result.no .stamp,.result.no .status{color:var(--bad)}
.status{font-family:var(--display);font-size:clamp(2.4rem,6vw,3.8rem);font-weight:800;letter-spacing:-.02em}
.headline{font-size:1.2rem;font-weight:600;margin:4px 0 12px}
.msg{max-width:36em;margin:0 auto;color:var(--muted)}
.meter{max-width:460px;margin:28px auto 6px;position:relative}
.m-track{height:12px;border-radius:99px;background:linear-gradient(90deg,var(--bad),var(--primary) 50%,var(--good));opacity:.9}
.m-knob{position:absolute;top:-7px;left:50%;width:26px;height:26px;margin-left:-13px;border-radius:50%;background:var(--card);border:5px solid var(--accent);box-shadow:var(--shadow);transition:left 1.4s cubic-bezier(.3,1.3,.4,1) .4s}
.m-lab{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted);margin-top:10px}
.conf{display:inline-block;margin-top:12px;padding:6px 14px;border-radius:99px;background:var(--line);font-size:.88rem;font-weight:600}
.tips{max-width:36em;margin:22px auto 0;text-align:left;padding:18px 22px;border-radius:18px;border:1px solid var(--line);background:rgba(166,200,226,.16);font-size:.95rem}
.tips b{display:block;margin-bottom:6px;font-family:var(--display)}
.tips ul{padding-left:18px}.tips li{margin:4px 0}
.summary{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:22px}
.summary span{padding:6px 14px;border-radius:99px;border:1px solid var(--line);font-size:.85rem}
.r-actions{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin-top:28px}
.conf-bit{position:absolute;width:9px;height:14px;border-radius:2px;top:150px;left:50%;pointer-events:none;animation:burst 1.5s cubic-bezier(.2,.8,.3,1) forwards}
@keyframes burst{to{transform:translate(var(--dx),var(--dy)) rotate(var(--r));opacity:0}}

/* analytics */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin-bottom:22px}
.kpi{padding:22px}
.kpi span{font-size:.9rem;color:var(--muted)}
.kpi strong{display:block;font-family:var(--display);font-size:2.6rem;font-weight:800;line-height:1.1;margin-top:6px}
.kpi.good strong{color:var(--good)}.kpi.bad strong{color:var(--bad)}
.charts{display:grid;grid-template-columns:1fr 1.5fr;gap:18px;margin-bottom:22px}
.charts .wide{grid-column:1/-1}
.card h3{font-size:1.15rem;margin-bottom:14px}
.cv{position:relative;height:270px}
.table-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px}
.table-head h3{margin:0}
.tbl{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.92rem;min-width:680px}
th{text-align:left;color:var(--muted);font-weight:500;padding:10px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:12px;border-bottom:1px solid var(--line);white-space:nowrap}
tbody tr{transition:background .2s}tbody tr:hover{background:var(--line)}
.badge{padding:4px 12px;border-radius:99px;font-weight:600;font-size:.82rem}
.badge.a{background:rgba(79,138,115,.18);color:var(--good)}.badge.r{background:rgba(176,98,91,.18);color:var(--bad)}
.empty{text-align:center;padding:36px 10px;color:var(--muted)}
.empty .btn{margin-top:14px}

/* about */
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-bottom:22px}
.step h3{font-size:1.2rem;margin:12px 0 6px}
.step p{color:var(--muted);font-size:.95rem}
.step .ico{width:46px;height:46px;border-radius:14px;background:var(--accent);color:var(--on-accent);display:grid;place-items:center}
.step .ico svg{width:24px;height:24px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.imp{display:grid;grid-template-columns:150px 1fr 52px;gap:12px;align-items:center;font-size:.92rem;margin:9px 0}
.imp .bar{height:10px;border-radius:99px;background:var(--line);overflow:hidden}
.imp .bar i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--primary),var(--accent));transition:width 1.2s cubic-bezier(.2,.9,.2,1)}
.imp em{font-style:normal;color:var(--muted);text-align:right}
.facts{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 16px}
.facts span{padding:6px 14px;border-radius:99px;border:1px solid var(--line);font-size:.85rem}
footer{text-align:center;color:var(--muted);font-size:.85rem;padding:30px 0 10px}
.toast{position:fixed;bottom:26px;left:50%;transform:translate(-50%,30px);opacity:0;background:var(--accent);color:var(--on-accent);padding:12px 22px;border-radius:99px;font-weight:600;z-index:100;transition:all .4s cubic-bezier(.2,1.2,.4,1);pointer-events:none}
.toast.show{opacity:1;transform:translate(-50%,0)}

@media(max-width:900px){
 .hero{grid-template-columns:1fr;min-height:0}.scene{height:400px;max-width:480px;margin:0 auto;width:100%}
 .grid2,.charts,.steps{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}
}
@media(max-width:760px){
 .burger{display:grid;margin-left:auto}.links{position:absolute;top:calc(100% + 10px);left:0;right:0;flex-direction:column;background:var(--glass);backdrop-filter:blur(18px);
 border:1px solid var(--line);border-radius:24px;padding:10px;display:none;box-shadow:var(--shadow)}
 .nav.open .links{display:flex;animation:viewIn .3s}.links a{padding:12px 16px}
 .nav{gap:10px}.imp{grid-template-columns:110px 1fr 46px}
}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
 .hero h1 .w i,.sub,.reading,.cta,.stats,.scene{opacity:1;transform:none}}
</style>
</head>
<body>
<div class="bg" aria-hidden="true">
 <span class="shape s-circle" style="width:90px;height:90px;left:6%;top:18%;animation-delay:-3s"></span>
 <span class="shape s-ring" style="width:150px;height:150px;right:8%;top:12%;animation-delay:-8s"></span>
 <span class="shape s-square" style="width:80px;height:80px;left:44%;top:8%;animation-delay:-5s"></span>
 <span class="shape s-tri" style="width:70px;height:62px;left:3%;top:62%;animation-delay:-11s"></span>
 <span class="shape s-plus" style="width:56px;height:56px;right:14%;top:58%;animation-delay:-2s"></span>
 <span class="shape s-circle" style="width:46px;height:46px;right:30%;bottom:8%;animation-delay:-9s"></span>
 <span class="shape s-ring" style="width:110px;height:110px;left:30%;bottom:6%;animation-delay:-6s"></span>
 <span class="shape s-square" style="width:60px;height:60px;right:4%;bottom:22%;animation-delay:-13s"></span>
</div>

<header class="nav" id="nav">
 <a class="brand" href="#home" aria-label="Lendora AI home">
  <svg viewBox="0 0 48 48" aria-hidden="true">
   <rect width="48" height="48" rx="15" fill="#385875"/>
   <path d="M15 10v22a4 4 0 0 0 4 4h16" fill="none" stroke="#F4F0E2" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
   <circle cx="32.5" cy="16.5" r="7.5" fill="#A6C8E2"/>
   <path d="M29 16.5l2.6 2.6 4.6-5" fill="none" stroke="#385875" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  Lendora <b>AI</b>
 </a>
 <nav class="links" aria-label="Main">
  <a href="#home" data-nav="home">Home</a><a href="#apply" data-nav="apply">Apply for Loan</a>
  <a href="#analytics" data-nav="analytics">Analytics</a><a href="#about" data-nav="about">About</a>
 </nav>
 <button class="icon-btn" id="theme" aria-label="Toggle light or dark mode">
  <svg class="moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
  <svg class="sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
 </button>
 <button class="icon-btn burger" id="burger" aria-label="Open menu"><svg viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></svg></button>
</header>

<main>
<!-- HOME -->
<section class="view" id="v-home"><div class="wrap">
 <div class="hero">
  <div>
   <h1 id="h1"></h1>
   <p class="sub">Smart Machine Learning predictions to help you understand your loan approval outcome.</p>
   <div class="reading"><span class="pulse"></span><span>Weighing&nbsp;<b id="tick">income against loan size</b></span></div>
   <div class="cta">
    <a class="btn" href="#apply">Predict my loan <svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
    <a class="btn ghost" href="#analytics">View analytics</a>
   </div>
   <div class="stats">
    <div class="stat"><strong data-count="__F__" id="st1">0</strong><span>factors analysed</span></div>
    <div class="stat"><strong data-count="__L__" id="st2">0</strong><span>decision paths learned</span></div>
    <div class="stat"><strong data-count="0" id="st3">0</strong><span>applications checked here</span></div>
   </div>
  </div>
  <div class="scene" aria-hidden="true">
   <div class="card scene-main">
    <div class="cap"><span class="pulse"></span>Illustration: approval signal</div>
    <svg class="gauge" viewBox="0 0 120 120"><circle class="g-track" cx="60" cy="60" r="50"/><circle class="g-val" id="gval" cx="60" cy="60" r="50"/></svg>
    <div class="gauge-txt"><b id="gnum">0%</b><span id="glab">reviewing</span></div>
    <div class="bars"><i style="--h:30%;--d:0s"></i><i style="--h:55%;--d:.3s"></i><i style="--h:42%;--d:.6s"></i><i style="--h:75%;--d:.9s"></i><i style="--h:60%;--d:1.2s"></i><i style="--h:92%;--d:1.5s"></i></div>
   </div>
   <div class="coin c1">$</div><div class="coin c2">$</div>
   <div class="tag t1"><svg viewBox="0 0 24 24"><path d="M3 11l9-7 9 7v9H3z"/><path d="M9 20v-6h6v6"/></svg>Home improvement</div>
   <div class="tag t2"><svg viewBox="0 0 24 24"><path d="M5 12l4 4 10-10"/></svg>Credit profile checked</div>
  </div>
 </div>
</div></section>

<!-- APPLY -->
<section class="view" id="v-apply"><div class="wrap">
 <div class="page-head"><h2>Tell us about the loan.</h2><p>Twelve details, four short sections. Lendora AI reads them with the trained model and returns a clear outcome.</p></div>
 <div id="formArea">
  <div class="progress"><i id="prog"></i></div>
  <div class="p-meta"><span id="progTxt">0 of 7 required answers</span><span>Sliders start at typical values. Adjust them to match you.</span></div>
  <div class="grid2">
   <div class="card sec"><h3>About you</h3><p class="hint">Basic personal details.</p>
    <div data-slider="person_age"></div>
    <div class="field"><div class="flabel">Gender</div><div class="chips" data-group="person_gender"></div></div>
    <div class="field"><div class="flabel">Education</div><div class="chips" data-group="person_education"></div></div>
    <div data-slider="person_emp_exp"></div>
   </div>
   <div class="card sec"><h3>Income &amp; home</h3><p class="hint">What comes in, and where you live.</p>
    <div class="field"><div class="flabel"><label for="person_income">Annual income</label></div><div class="money"><span>$</span><input type="number" id="person_income" min="0" placeholder="e.g. 60000" inputmode="numeric"></div></div>
    <div class="field"><div class="flabel">Home ownership</div><div class="chips" data-group="person_home_ownership"></div></div>
   </div>
   <div class="card sec"><h3>The loan</h3><p class="hint">How much, what for, at what rate.</p>
    <div class="field"><div class="flabel"><label for="loan_amnt">Loan amount</label></div><div class="money"><span>$</span><input type="number" id="loan_amnt" min="0" placeholder="e.g. 12000" inputmode="numeric"></div>
     <div class="ratio"><span id="ratioTxt">Loan vs. income appears once both are filled.</span><div class="rb"><i id="ratioBar"></i></div></div></div>
    <div class="field"><div class="flabel">Loan purpose</div><div class="chips" data-group="loan_intent"></div></div>
    <div data-slider="loan_int_rate"></div>
   </div>
   <div class="card sec"><h3>Credit profile</h3><p class="hint">How you have handled credit so far.</p>
    <div data-slider="credit_score"></div>
    <div data-slider="cb_person_cred_hist_length"></div>
    <div class="field"><div class="flabel">Previous loan default on file</div><div class="chips" data-group="previous_loan_defaults_on_file"></div></div>
   </div>
  </div>
  <div class="err" id="err" role="alert"></div>
  <div class="form-actions">
   <button class="btn" id="predict">Predict Loan Status <svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg></button>
   <button class="btn ghost" id="sample" type="button">Try a sample profile</button>
   <span class="grow"></span>
   <button class="btn ghost" id="reset" type="button">Reset form</button>
  </div>
 </div>

 <div class="card result" id="result" aria-live="polite">
  <div class="stamp" id="stamp"></div>
  <div class="status" id="rStatus"></div>
  <div class="headline" id="rHead"></div>
  <p class="msg" id="rMsg"></p>
  <div class="meter"><div class="m-track"></div><div class="m-knob" id="knob"></div><div class="m-lab"><span>Rejected</span><span>Approved</span></div></div>
  <div class="conf" id="rConf"></div>
  <div class="tips" id="rTips"></div>
  <div class="summary" id="rSummary"></div>
  <div class="r-actions">
   <button class="btn ghost" id="edit">Edit and re-check</button>
   <button class="btn" id="newApp">New application</button>
   <a class="btn ghost" href="#analytics">See analytics</a>
  </div>
 </div>
</div></section>

<!-- ANALYTICS -->
<section class="view" id="v-analytics"><div class="wrap">
 <div class="page-head"><h2>Every check, at a glance.</h2><p>Results from applications run in this app. They are saved on the server and can be exported.</p></div>
 <div class="kpis">
  <div class="card kpi"><span>Total applications</span><strong id="k1">0</strong></div>
  <div class="card kpi good"><span>Approved</span><strong id="k2">0</strong></div>
  <div class="card kpi bad"><span>Rejected</span><strong id="k3">0</strong></div>
  <div class="card kpi"><span>Approval rate</span><strong id="k4">0%</strong></div>
 </div>
 <div class="charts">
  <div class="card"><h3>Outcome split</h3><div class="cv"><canvas id="c1"></canvas></div></div>
  <div class="card"><h3>Outcomes by loan purpose</h3><div class="cv"><canvas id="c2"></canvas></div></div>
  <div class="card wide"><h3>Approval rate over recent applications</h3><div class="cv"><canvas id="c3"></canvas></div></div>
 </div>
 <div class="card">
  <div class="table-head"><h3>Application history</h3>
   <div style="display:flex;gap:10px;flex-wrap:wrap">
    <a class="btn small" id="export" href="/export.csv" download>Export CSV</a>
    <button class="btn small ghost" id="clear">Clear history</button></div></div>
  <div class="tbl" id="histBox"></div>
 </div>
</div></section>

<!-- ABOUT -->
<section class="view" id="v-about"><div class="wrap">
 <div class="page-head"><h2>How Lendora AI decides.</h2><p>A trained decision tree compares your application with the patterns it learned from past loans.</p></div>
 <div class="steps">
  <div class="card step"><div class="ico"><svg viewBox="0 0 24 24"><path d="M4 5h16M4 12h16M4 19h10"/></svg></div><h3>You share the details</h3><p>Personal, income, loan and credit information go into one short form.</p></div>
  <div class="card step"><div class="ico"><svg viewBox="0 0 24 24"><circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="12" r="2.5"/><circle cx="6" cy="18" r="2.5"/><path d="M8.5 6H12a3 3 0 0 1 3 3v0M8.5 18H12a3 3 0 0 0 3-3v0"/></svg></div><h3>The model walks its tree</h3><p>Your answers are encoded exactly as in training and followed through the decision paths.</p></div>
  <div class="card step"><div class="ico"><svg viewBox="0 0 24 24"><path d="M5 12l4 4 10-10"/></svg></div><h3>You get a clear outcome</h3><p>Approved or Rejected, with a plain-language message and what to review next.</p></div>
 </div>
 <div class="card">
  <h3>What the model weighs most</h3>
  <div class="facts" id="facts"></div>
  <div id="imp"></div>
  <p class="note" style="margin-top:18px">Lendora AI is a learning and demonstration tool. Its predictions are estimates and are not a lender's decision or financial advice.</p>
 </div>
</div></section>
</main>
<footer>Lendora AI &middot; Loan approval prediction with machine learning</footer>

<div class="loader" id="loader" role="status"><div class="loader-box">
 <div class="stack"><i></i><i></i><i></i><i></i></div>
 <p id="lmsg">Reading your profile</p><small>Consulting the decision tree</small>
</div></div>
<div class="toast" id="toast"></div>

<script>
const CFG = __CONFIG__;
const $=(s,r=document)=>r.querySelector(s), $$=(s,r=document)=>[...r.querySelectorAll(s)];
const fmt=n=>new Intl.NumberFormat('en-US').format(n), money=n=>'$'+fmt(Math.round(n));
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
let toastT;function toast(t){const e=$('#toast');e.textContent=t;e.classList.add('show');clearTimeout(toastT);toastT=setTimeout(()=>e.classList.remove('show'),2600)}

/* ---------- theme ---------- */
try{const t=localStorage.getItem('lendora-theme');if(t)document.documentElement.dataset.theme=t;else if(matchMedia('(prefers-color-scheme: dark)').matches)document.documentElement.dataset.theme='dark'}catch(e){}
$('#theme').onclick=()=>{const d=document.documentElement,n=d.dataset.theme==='dark'?'light':'dark';d.dataset.theme=n;try{localStorage.setItem('lendora-theme',n)}catch(e){}
 if($('#v-analytics').classList.contains('active'))loadAnalytics()};
$('#burger').onclick=()=>$('#nav').classList.toggle('open');

/* ---------- hero title ---------- */
const title=['Your','Loan','Journey,','Simplified.'];
$('#h1').innerHTML=title.map((w,i)=>`<span class="w${i>1?' hl':''}"><i style="--i:${i}">${w}</i></span>`).join('');
const phrases=['income against loan size','your credit score','repayment history','the purpose of the loan','your home situation'];
let pi=0;setInterval(()=>{const t=$('#tick');t.classList.add('out');setTimeout(()=>{pi=(pi+1)%phrases.length;t.textContent=phrases[pi];t.classList.remove('out')},300)},2400);
const gv=[[.87,'likely approved'],[.34,'needs review'],[.72,'looks promising'],[.18,'unlikely']];let gi=0;
function gauge(){const [v,l]=gv[gi++%gv.length];$('#gval').style.strokeDashoffset=314*(1-v);let n=0;const el=$('#gnum');$('#glab').textContent=l;
 const t0=performance.now();(function f(t){const p=Math.min(1,(t-t0)/1500);el.textContent=Math.round(v*100*p)+'%';if(p<1)requestAnimationFrame(f)})(t0)}
setInterval(gauge,3600);setTimeout(gauge,900);
function count(el,to,dur=1400){const t0=performance.now();(function f(t){const p=Math.min(1,(t-t0)/dur),e=1-Math.pow(1-p,3);el.textContent=fmt(Math.round(to*e));if(p<1)requestAnimationFrame(f)})(t0)}
function heroStats(){count($('#st1'),CFG.facts.features);count($('#st2'),CFG.facts.leaves);
 fetch('/api/stats').then(r=>r.json()).then(s=>count($('#st3'),s.total)).catch(()=>{})}

/* ---------- router ---------- */
function show(name){if(!['home','apply','analytics','about'].includes(name))name='home';
 $$('.view').forEach(v=>v.classList.toggle('active',v.id==='v-'+name));
 $$('[data-nav]').forEach(a=>a.classList.toggle('active',a.dataset.nav===name));
 $('#nav').classList.remove('open');window.scrollTo({top:0,behavior:reduce?'auto':'smooth'});
 if(name==='home')heroStats();if(name==='analytics')loadAnalytics();if(name==='about')renderAbout()}
addEventListener('hashchange',()=>show(location.hash.slice(1)));

/* ---------- form build ---------- */
const GROUPS=['person_gender','person_education','person_home_ownership','loan_intent','previous_loan_defaults_on_file'];
GROUPS.forEach(g=>{const box=$(`[data-group=${g}]`);box.innerHTML=CFG.options[g].map(o=>`<label class="chip"><input type="radio" name="${g}" value="${esc(o)}"><span>${esc(o)}</span></label>`).join('')});
const SLIDERS={person_age:['Age',18,80,1,30,'yrs'],person_emp_exp:['Work experience',0,50,1,5,'yrs'],loan_int_rate:['Interest rate',5,20,.01,11,'%'],
 cb_person_cred_hist_length:['Credit history length',0,40,1,6,'yrs'],credit_score:['Credit score',300,850,1,650,'']};
Object.entries(SLIDERS).forEach(([id,[l,min,max,step,val,u]])=>{
 $(`[data-slider=${id}]`).outerHTML=`<div class="field"><div class="flabel"><label for="${id}">${l}</label><span class="numbox"><input type="number" id="${id}_n" min="${min}" max="${max}" step="${step}" value="${val}" aria-label="${l} value"><em>${u}</em></span></div><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;
 const r=$('#'+id),n=$('#'+id+'_n');const paint=()=>r.style.setProperty('--p',((r.value-min)/(max-min)*100)+'%');
 r.oninput=()=>{n.value=r.value;paint()};n.oninput=()=>{if(n.value!==''){r.value=Math.min(max,Math.max(min,n.value));paint()}};
 n.onblur=()=>{n.value=r.value};paint();r._paint=paint});

const REQ=[['person_gender','Gender'],['person_education','Education'],['person_income','Annual income'],['person_home_ownership','Home ownership'],['loan_amnt','Loan amount'],['loan_intent','Loan purpose'],['previous_loan_defaults_on_file','Previous default']];
const val=id=>{const r=$(`input[name=${id}]:checked`);if(r)return r.value;const e=$('#'+id);return e?e.value:''};
function refresh(){const done=REQ.filter(([k])=>val(k)!==''&&!(['person_income','loan_amnt'].includes(k)&&+val(k)<=0)).length;
 $('#prog').style.width=done/REQ.length*100+'%';$('#progTxt').textContent=`${done} of ${REQ.length} required answers`;
 const inc=+val('person_income'),ln=+val('loan_amnt');
 if(inc>0&&ln>0){const p=ln/inc*100;$('#ratioTxt').textContent=`Loan is ${p.toFixed(0)}% of annual income`;const b=$('#ratioBar');b.style.width=Math.min(100,p*2)+'%';b.style.background=p>=30?'var(--bad)':'var(--accent)'}
 else{$('#ratioTxt').textContent='Loan vs. income appears once both are filled.';$('#ratioBar').style.width='0'}}
$('#v-apply').addEventListener('input',refresh);$('#v-apply').addEventListener('change',refresh);

function setVal(id,v){if(GROUPS.includes(id)){const r=$(`input[name=${id}][value="${v}"]`);if(r)r.checked=true}else{const e=$('#'+id);e.value=v;if(e.type==='range'){$('#'+id+'_n').value=v;e._paint()}}}
$('#sample').onclick=()=>{Object.entries({person_gender:'Female',person_education:'Bachelor',person_income:72000,person_home_ownership:'Rent',loan_amnt:9000,loan_intent:'Education',
 previous_loan_defaults_on_file:'No',person_age:28,person_emp_exp:5,loan_int_rate:10.5,cb_person_cred_hist_length:5,credit_score:690}).forEach(([k,v])=>setVal(k,v));refresh();toast('Sample profile filled in')};
function resetForm(){$$('#formArea input[type=radio]').forEach(r=>r.checked=false);['person_income','loan_amnt'].forEach(i=>$('#'+i).value='');
 Object.entries(SLIDERS).forEach(([id,s])=>setVal(id,s[4]));$('#err').classList.remove('show');refresh()}
$('#reset').onclick=()=>{resetForm();toast('Form reset')};

/* ---------- predict ---------- */
function payload(){const p={};GROUPS.forEach(g=>p[g]=val(g));
 ['person_age','person_emp_exp','loan_int_rate','cb_person_cred_hist_length','credit_score','person_income','loan_amnt'].forEach(k=>p[k]=val(k));return p}
function fail(msg){const e=$('#err');e.textContent=msg;e.classList.remove('show');void e.offsetWidth;e.classList.add('show')}
let lt;$('#predict').onclick=async()=>{
 const miss=REQ.filter(([k])=>val(k)===''||(['person_income','loan_amnt'].includes(k)&&+val(k)<=0)).map(r=>r[1]);
 if(miss.length)return fail('Please complete: '+miss.join(', ')+'.');
 $('#err').classList.remove('show');const body=payload();
 const L=$('#loader');L.classList.add('show');const steps=['Reading your profile','Weighing '+CFG.facts.features+' factors','Walking the decision tree','Preparing your result'];let s=0;
 $('#lmsg').textContent=steps[0];lt=setInterval(()=>{$('#lmsg').textContent=steps[++s%steps.length]},650);
 try{const [res]=await Promise.all([fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),new Promise(r=>setTimeout(r,reduce?200:2200))]);
  const data=await res.json();if(!res.ok)throw new Error(data.error||'Something went wrong. Try again.');showResult(data,body)}
 catch(e){fail(e.message)}finally{clearInterval(lt);L.classList.remove('show')}};

function showResult(d,b){
 const R=$('#result');R.className='card result show '+(d.approved?'ok':'no');$('#formArea').style.display='none';
 $('#stamp').innerHTML=d.approved?'<svg viewBox="0 0 70 70"><path d="M14 36l15 15 28-31"/></svg>':'<svg viewBox="0 0 70 70"><path d="M17 17l36 36M53 17L17 53"/></svg>';
 $('#rStatus').textContent=d.status;$('#rHead').textContent=d.headline;$('#rMsg').textContent=d.message;
 const knob=$('#knob');knob.style.transition='none';knob.style.left='50%';void knob.offsetWidth;knob.style.transition='';
 const pos=d.probability_approved!=null?d.probability_approved*100:(d.approved?100:0);setTimeout(()=>knob.style.left=Math.min(97,Math.max(3,pos))+'%',50);
 const c=$('#rConf');if(d.confidence!=null&&!d.clear_cut){c.textContent='Model confidence: '+(d.confidence*100).toFixed(1)+'%'}else{c.textContent='Clear-cut decision: the model reached a single, unambiguous outcome'}
 $('#rTips').innerHTML=`<b>${d.approved?'Before you go ahead':'Worth reviewing'}</b><ul>${d.tips.map(t=>`<li>${esc(t)}</li>`).join('')}</ul>`;
 $('#rSummary').innerHTML=[money(b.loan_amnt),b.loan_intent,Math.round(d.loan_percent_income*100)+'% of income','Credit score '+b.credit_score].map(t=>`<span>${esc(t)}</span>`).join('');
 window.scrollTo({top:0,behavior:reduce?'auto':'smooth'});if(d.approved&&!reduce)confetti(R)}
function confetti(box){const cols=['#A6C8E2','#385875','#4f8a73','#F4F0E2'];
 for(let i=0;i<34;i++){const e=document.createElement('i');e.className='conf-bit';const a=Math.random()*Math.PI*2,r=140+Math.random()*190;
  e.style.cssText=`background:${cols[i%4]};--dx:${Math.cos(a)*r}px;--dy:${Math.sin(a)*r-60}px;--r:${Math.random()*720}deg;animation-delay:${Math.random()*.25}s`;box.appendChild(e);setTimeout(()=>e.remove(),2000)}}
function backToForm(){$('#result').classList.remove('show');$('#formArea').style.display='';window.scrollTo({top:0,behavior:'smooth'})}
$('#edit').onclick=backToForm;$('#newApp').onclick=()=>{resetForm();backToForm()};

/* ---------- analytics ---------- */
let charts={};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
async function loadAnalytics(){
 const [s,h]=await Promise.all([fetch('/api/stats').then(r=>r.json()),fetch('/api/history').then(r=>r.json())]);
 count($('#k1'),s.total,900);count($('#k2'),s.approved,900);count($('#k3'),s.rejected,900);
 const k4=$('#k4'),t0=performance.now();(function f(t){const p=Math.min(1,(t-t0)/900);k4.textContent=(s.rate*p).toFixed(1)+'%';if(p<1)requestAnimationFrame(f)})(t0);
 drawCharts(s);drawHistory(h)}
function drawCharts(s){if(typeof Chart==='undefined')return;
 Object.values(charts).forEach(c=>c.destroy());const txt=css('--text'),mut=css('--muted'),line=css('--line'),good=css('--good'),bad=css('--bad'),pri=css('--primary'),acc=css('--accent');
 Chart.defaults.color=mut;Chart.defaults.font.family="'Figtree',system-ui,sans-serif";
 charts.a=new Chart($('#c1'),{type:'doughnut',data:{labels:['Approved','Rejected'],datasets:[{data:s.total?[s.approved,s.rejected]:[0,0],backgroundColor:[good,bad],borderColor:css('--card'),borderWidth:4,hoverOffset:10}]},
  options:{maintainAspectRatio:false,cutout:'68%',plugins:{legend:{position:'bottom',labels:{usePointStyle:true,color:txt}}}}});
 const ps=Object.keys(s.by_purpose);
 charts.b=new Chart($('#c2'),{type:'bar',data:{labels:ps,datasets:[{label:'Approved',data:ps.map(p=>s.by_purpose[p].Approved),backgroundColor:good,borderRadius:8},{label:'Rejected',data:ps.map(p=>s.by_purpose[p].Rejected),backgroundColor:bad,borderRadius:8}]},
  options:{maintainAspectRatio:false,plugins:{legend:{position:'bottom',labels:{usePointStyle:true,color:txt}}},scales:{x:{stacked:true,grid:{display:false}},y:{stacked:true,beginAtZero:true,ticks:{precision:0},grid:{color:line}}}}});
 charts.c=new Chart($('#c3'),{type:'line',data:{labels:s.trend.map(t=>'#'+t.n),datasets:[{label:'Approval rate %',data:s.trend.map(t=>t.rate),borderColor:acc,backgroundColor:pri+'66',fill:true,tension:.35,pointRadius:4,pointBackgroundColor:acc}]},
  options:{maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{min:0,max:100,grid:{color:line},ticks:{callback:v=>v+'%'}},x:{grid:{display:false}}}}})}
function drawHistory(h){const box=$('#histBox');
 if(!h.length){box.innerHTML='<div class="empty">No applications yet. Run your first check to see it here.<br><a class="btn small" href="#apply">Apply for a loan</a></div>';return}
 box.innerHTML='<table><thead><tr><th>Time</th><th>Age</th><th>Education</th><th>Income</th><th>Loan</th><th>Purpose</th><th>Credit score</th><th>Prev. default</th><th>Result</th></tr></thead><tbody>'+
 h.map(r=>`<tr><td>${esc(r.timestamp)}</td><td>${esc(r.age)}</td><td>${esc(r.education)}</td><td>${money(r.income)}</td><td>${money(r.loan_amount)}</td><td>${esc(r.loan_purpose)}</td><td>${esc(r.credit_score)}</td><td>${esc(r.previous_default)}</td><td><span class="badge ${r.result==='Approved'?'a':'r'}">${esc(r.result)}</span></td></tr>`).join('')+'</tbody></table>'}
$('#clear').onclick=async()=>{if(!confirm('Clear all saved application history? This cannot be undone.'))return;await fetch('/api/history',{method:'DELETE'});toast('History cleared');loadAnalytics()};
$('#export').addEventListener('click',()=>toast('Exporting CSV'));

/* ---------- about ---------- */
function renderAbout(){const f=CFG.facts;$('#facts').innerHTML=[f.model,f.features+' input features',fmt(f.leaves)+' decision leaves','depth '+f.depth].map(t=>`<span>${esc(t)}</span>`).join('');
 const top=CFG.importances.slice(0,8),max=top.length?top[0].value:1;
 $('#imp').innerHTML=top.map(i=>`<div class="imp"><span>${esc(i.name)}</span><div class="bar"><i data-w="${i.value/max*100}"></i></div><em>${(i.value*100).toFixed(0)}%</em></div>`).join('');
 requestAnimationFrame(()=>setTimeout(()=>$$('#imp .bar i').forEach(b=>b.style.width=b.dataset.w+'%'),60))}

show(location.hash.slice(1));
</script>
</body>
</html>
"""

# Hero counters are filled by JS from the real model; placeholders keep the HTML valid.
PAGE = PAGE.replace("__F__", "0").replace("__L__", "0")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
