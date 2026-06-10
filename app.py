from flask import Flask, render_template, request, jsonify, url_for
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import pandas as pd
import os
import json
import numpy as np

# Add safetensors loader for robustness
try:
    from safetensors.torch import load_file
except ImportError:
    load_file = None

app = Flask(__name__)

# ==========================================
#  1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Relative paths with environment overrides for deployment.
MODEL_PATH = os.environ.get("ACSA_MODEL_PATH", os.path.join(BASE_DIR, "acsa_model_output"))
JSON_ASPECTS_PATH = os.environ.get(
    "ACSA_ASPECTS_PATH",
    os.path.join(BASE_DIR, "data", "investment_app_aspects.json"),
)
DATA_FILE_PATH = os.environ.get(
    "ACSA_DATA_PATH",
    os.path.join(BASE_DIR, "data", "ACSA_Predictions.csv"),
)

# Labels for the model (0: Negative, 1: Neutral, 2: Positive)
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# ==========================================
#  2. LOAD RESOURCES (MODEL + JSON)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = None
model = None
aspect_keywords = {}

# --- A. Load Aspect Keywords JSON ---
try:
    print(f"⏳ Loading Aspect Keywords from: {JSON_ASPECTS_PATH}...")
    with open(JSON_ASPECTS_PATH, "r", encoding="utf-8") as f:
        aspect_keywords = json.load(f)
    print(f"✅ Loaded {len(aspect_keywords)} aspect categories.")
except Exception as e:
    print(f"❌ Error loading JSON: {e}")
    aspect_keywords = {}

# --- B. Load ACSA Model ---
try:
    if os.path.exists(MODEL_PATH):
        print(f"⏳ Loading ACSA Model from: {MODEL_PATH}...")
        tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
        model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval()
        print("✅ ACSA Model Loaded Successfully!")
    else:
        print(f"⚠️ Model folder not found at {MODEL_PATH}. Prediction features will be disabled.")
except Exception as e:
    print(f"❌ Model Load Error: {e}")
    model = None

# ==========================================
#  3. HELPER FUNCTIONS
# ==========================================

def detect_aspects(text):
    """Detects aspects in text using the loaded JSON keywords."""
    text_lower = str(text).lower()
    found_aspects = []
    
    for aspect, data in aspect_keywords.items():
        all_kws = data.get("keywords", []) + data.get("positive", []) + data.get("negative", [])
        if any(kw in text_lower for kw in all_kws):
            found_aspects.append(aspect)
            
    return list(set(found_aspects))

def get_data_frame():
    """Helper to safely load the CSV and normalize column names."""
    try:
        if not os.path.exists(DATA_FILE_PATH):
            return pd.DataFrame()
        
        df = pd.read_csv(DATA_FILE_PATH)
        
        # Standardize column names to match the new Batch Script (detected_aspect)
        # If the file uses 'predicted_aspect' (old version), rename it.
        if 'predicted_aspect' in df.columns and 'detected_aspect' not in df.columns:
            df.rename(columns={'predicted_aspect': 'detected_aspect'}, inplace=True)

        return df
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return pd.DataFrame()

def calculate_aspect_scores(df):
    if df.empty: return pd.DataFrame()

    try:
        # Filter for known platforms if needed, or keep all
        target_platforms = ['StashAway', 'Wahed', 'YahooOnlineInvesting', 'InvestingCom', 'Moomoo', 'myAsnb']
        # If your CSV has other platforms, add them here or remove this filter
        df = df[df['platform'].isin(target_platforms)].copy()

        # Normalize strings
        df['predicted_sentiment'] = df['predicted_sentiment'].str.lower().str.strip()
        df['detected_aspect'] = df['detected_aspect'].str.lower().str.strip()

        # Group by Platform + Aspect -> Count Sentiments
        counts = df.groupby(['platform', 'detected_aspect'])['predicted_sentiment'].value_counts().unstack(fill_value=0)
        
        # Ensure all columns exist
        for col in ['positive', 'negative', 'neutral']:
            if col not in counts.columns: counts[col] = 0

        counts['Total'] = counts['positive'] + counts['negative'] + counts['neutral']
        
        # Calculate Score (Positive % as a simple metric)
        counts['Score'] = (counts['positive'] / counts['Total']).where(counts['Total'] > 0, 0.0)
        
        return counts['Score'].unstack().fillna(0.0)
    except Exception as e:
        print(f"Error calculating scores: {e}")
        return pd.DataFrame()

def get_ranking_stats(aspect1, aspect2, weight1=0.7, weight2=0.3):
    df = get_data_frame()
    if df.empty: return None

    df_scores = calculate_aspect_scores(df)
    if df_scores.empty: return None

    # Normalization Map (Map UI dropdown values to CSV values)
    aspect_map = {
        'financial_features': 'financial_features',
        'Performance': 'performance', 'performance': 'performance',
        'user_experince': 'user_experience', 'user_experience': 'user_experience',
        'trust_security': 'trust_security', 'usability_interface': 'usability_interface',
        'customer_support': 'support_maintenance', 'support_maintenance': 'support_maintenance'
    }
    
    a1 = aspect_map.get(aspect1, aspect1.lower())
    a2 = aspect_map.get(aspect2, aspect2.lower())

    # Check if these aspects exist in our data
    if a1 not in df_scores.columns or a2 not in df_scores.columns:
        print(f"Aspects {a1} or {a2} not found in data columns: {df_scores.columns}")
        return None

    df_scores['Final_Score'] = (df_scores[a1] * weight1) + (df_scores[a2] * weight2)
    ranked = df_scores.sort_values(by='Final_Score', ascending=False)
    
    results = []
    for rank, (platform, row) in enumerate(ranked.iterrows(), 1):
        results.append({
            'rank': rank, 
            'platform': platform,
            'final_score': round(row['Final_Score'], 4),
            'sentiment_pct': int(row['Final_Score'] * 100),
            'aspect1_score': round(row[a1] * 100, 1), 
            'aspect2_score': round(row[a2] * 100, 1)
        })
    return results

# ==========================================
#  4. ROUTES & API
# ==========================================

@app.route('/')
def home(): 
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None and tokenizer is not None,
        'data_file_found': os.path.exists(DATA_FILE_PATH),
    })

@app.route('/recommendation', methods=['GET', 'POST'])
def recommendation():
    result_data = None
    full_ranking = []
    
    if request.method == 'POST':
        a1 = request.form.get('Aspect1')
        a2 = request.form.get('Aspect2') 
        
        if a1 and a2:
            ranking_list = get_ranking_stats(a1, a2)
            if ranking_list:
                full_ranking = ranking_list
                stats = ranking_list[0]
                result_data = {
                    'platform': stats['platform'],
                    'investment_amount': "Flexible",
                    'risk_tolerance': "Moderate", 
                    'investment_goal': "Capital Growth",
                    'overall_score': stats['final_score'],
                    'recommendation': "Best Match",
                    'sentiment_score': stats['sentiment_pct'],
                    'platform_rating': round(stats['final_score'] * 10, 1),
                    'risk_match': 98,
                    'recommendation_text': f"Based on {a1} and {a2}, {stats['platform']} is highly recommended."
                }
    return render_template('RPage.html', recommendation_result=result_data, full_ranking=full_ranking)

@app.route('/Absa-Analyzer', methods=['GET', 'POST'])
def absa_analyzer(): 
    return render_template('Absa-Analyzer.html')

@app.route('/app-analysis')
def app_analysis(): 
    return render_template('App-Analysis.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Analyzes single review text and appends to CSV.
    """
    data = request.get_json(silent=True) or {}
    text = data.get('text', '').strip()
    platform = data.get('platform', 'Web_Analyzer')
    score = data.get('score', 0)

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    if not model or not tokenizer:
        return jsonify({'error': 'ACSA Model not loaded. Check server logs.'}), 500

    display_output = []
    saved_count = 0

    try:
        # Step 1: Detect Aspects
        detected_aspects_list = detect_aspects(text)

        if not detected_aspects_list:
            return jsonify({'result': "No specific investment aspects detected."})

        # Step 2: Predict and Save
        new_rows = []
        for aspect in detected_aspects_list:
            with torch.no_grad():
                inputs = tokenizer(
                    text, aspect,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128
                ).to(device)

                outputs = model(**inputs)
                pred_id = torch.argmax(outputs.logits, dim=1).item()
                sentiment = ID2LABEL[pred_id]

            display_output.append(f"Aspect: {aspect} → Sentiment: {sentiment}")

            # Prepare row matching the new CSV structure
            new_rows.append({
                'content': text,         # For compatibility if used
                'review': text,          # Main text field
                'score': score,
                'normalized': text,      # Placeholder
                'platform': platform,
                'detected_aspect': aspect,     # Consistent with batch script
                'predicted_sentiment': sentiment
            })
            saved_count += 1

        # Step 3: Append to CSV
        if new_rows:
            df_new = pd.DataFrame(new_rows)
            # Ensure file exists or create it with headers
            header = not os.path.exists(DATA_FILE_PATH)
            df_new.to_csv(DATA_FILE_PATH, mode='a', header=header, index=False)

        
        final_message = "\n".join(display_output)
        print(f"✅ Saved {saved_count} entries for {platform}")
        return jsonify({'result': final_message})

    except Exception as e:
        print(f"Analysis Error: {e}")
        return jsonify({'error': str(e)}), 500

# --- Charts Endpoints ---

# In app.py

@app.route('/get_analysis_data')
def get_analysis_data():
    try:
        df = get_data_frame()
        if df.empty: return jsonify({})
        counts = df['predicted_sentiment'].str.lower().str.strip().value_counts()
        
        # --- FIX: Added Neutral ---
        return jsonify({
            "Positive": int(counts.get("positive", 0)), 
            "Neutral": int(counts.get("neutral", 0)),  # <--- NEW LINE
            "Negative": int(counts.get("negative", 0))
        })
    except: return jsonify({})

@app.route('/get_absa_charts')
def get_absa_charts():
    try:
        df = get_data_frame()
        if df.empty: return jsonify({})
        
        df['predicted_sentiment'] = df['predicted_sentiment'].str.lower().str.strip()
        overall = df['predicted_sentiment'].value_counts()
        
        aspect_group = df.groupby(['detected_aspect', 'predicted_sentiment']).size().unstack(fill_value=0)
        aspect_group['Total'] = aspect_group.sum(axis=1)
        top5 = aspect_group.sort_values(by='Total', ascending=False).head(5)
        
        # --- FIX: Added Neutral List ---
        return jsonify({
            "overall": {
                "Positive": int(overall.get("positive", 0)), 
                "Neutral": int(overall.get("neutral", 0)), # <--- NEW LINE
                "Negative": int(overall.get("negative", 0))
            },
            "aspects": top5.index.tolist(),
            "positive": top5.get('positive', pd.Series(0, index=top5.index)).tolist(),
            "neutral": top5.get('neutral', pd.Series(0, index=top5.index)).tolist(), # <--- NEW LINE
            "negative": top5.get('negative', pd.Series(0, index=top5.index)).tolist()
        })
    except Exception as e:
        print(f"Chart Error: {e}")
        return jsonify({})

@app.route('/get_platform_sentiment_data')
def get_platform_sentiment_data():
    try:
        df = get_data_frame()
        if df.empty: return jsonify({})
        
        # Only keep rows with valid platform names (exclude generic 'Web_Analyzer' if you want)
        # df = df[df['platform'] != 'Web_Analyzer'] 
        
        df['predicted_sentiment'] = df['predicted_sentiment'].str.lower().str.strip()
        
        total = df.groupby('platform')['predicted_sentiment'].count()
        pos = df[df['predicted_sentiment'] == 'positive'].groupby('platform')['predicted_sentiment'].count()
        pos = pos.reindex(total.index, fill_value=0)
        
        # Calculate Percentage Positive
        scores = (pos / total * 100).round(1).sort_values(ascending=False)
        
        return jsonify({
            "labels": scores.index.tolist(), 
            "data": scores.values.tolist(),
            "backgroundColor": ['#4CAF50' if s >= 70 else '#FF9800' if s >= 50 else '#F44336' for s in scores]
        })
    except: return jsonify({})

@app.route('/get_aspect_platform_comparison_data')
def get_aspect_platform_comparison_data():
    try:
        df = get_data_frame()
        df_scores = calculate_aspect_scores(df) * 100
        if df_scores.empty: return jsonify({"aspects": [], "datasets": []})
        
        datasets = []
        colors = ['#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF', '#FF9F40']
        for i, (plat, row) in enumerate(df_scores.iterrows()):
            color = colors[i % len(colors)]
            datasets.append({
                "label": plat, 
                "data": row.values.tolist(),
                "backgroundColor": color + '33', 
                "borderColor": color, 
                "borderWidth": 2, 
                "pointBackgroundColor": color
            })
        return jsonify({"aspects": df_scores.columns.tolist(), "datasets": datasets})
    except: return jsonify({})

@app.route('/get_rating_distribution')
def get_rating_distribution():
    try:
        df = get_data_frame()
        if df.empty: return jsonify({})
        
        # Ensure score is numeric
        df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0).astype(int)
        counts = df['score'].value_counts().sort_index()
        labels = [1, 2, 3, 4, 5]
        return jsonify({"labels": [f"{i} Stars" for i in labels], "data": [int(counts.get(i, 0)) for i in labels]})
    except: return jsonify({})

@app.route('/get_sentiment_vs_rating')
def get_sentiment_vs_rating():
    try:
        df = get_data_frame()
        if df.empty: return jsonify({})
        
        df['score'] = pd.to_numeric(df['score'], errors='coerce').fillna(0).astype(int)
        df['predicted_sentiment'] = df['predicted_sentiment'].str.lower().str.strip()
        
        grouped = df.groupby(['score', 'predicted_sentiment']).size().unstack(fill_value=0)
        labels = [1, 2, 3, 4, 5]
        grouped = grouped.reindex(labels, fill_value=0)
        
        return jsonify({
            "labels": [f"{i} Stars" for i in labels],
            "positive": grouped.get('positive', pd.Series(0, index=labels)).tolist(),
            "negative": grouped.get('negative', pd.Series(0, index=labels)).tolist()
        })
    except: return jsonify({})

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "").lower() in {"1", "true", "yes", "on"}
    app.run(host="0.0.0.0", port=port, debug=debug)
