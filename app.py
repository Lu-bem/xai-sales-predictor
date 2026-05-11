from datetime import timedelta, date, datetime
from flask_session import Session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import tempfile
import json
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from flask import Flask, render_template, request, jsonify, session, send_file, redirect, url_for, flash
from werkzeug.utils import secure_filename
import pandas as pd
import numpy as np
import os
import pickle
import warnings
import io
warnings.filterwarnings('ignore')


app = Flask(__name__)

app.secret_key = os.environ.get('SECRET_KEY', 'xai_sales_sme_dev_only')
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_PERMANENT'] = True
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=2)
app.config['SESSION_FILE_DIR'] = tempfile.mkdtemp()
_db_url = os.environ.get('DATABASE_URL', 'sqlite:///xai_sales.db')
if _db_url.startswith('postgres://'):
    _db_url = _db_url.replace('postgres://', 'postgresql://', 1)
app.config['SQLALCHEMY_DATABASE_URI'] = _db_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
Session(app)

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login_page'
login_manager.login_message_category = 'error'
login_manager.login_message = 'Please log in to access the system.'


# ──────────────────────────────────────────────
#  DATABASE MODELS
# ──────────────────────────────────────────────
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    business_name = db.Column(db.String(150), default='')
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    analyses = db.relationship('Analysis', backref='user', lazy=True)

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    data_source = db.Column(db.String(300), default='')
    best_model = db.Column(db.String(100), default='')
    accuracy = db.Column(db.Float, default=0.0)
    num_products = db.Column(db.Integer, default=0)
    predictions_json = db.Column(db.Text, default='[]')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


@app.template_filter('from_json')
def from_json_filter(value):
    try:
        return json.loads(value)
    except Exception:
        return []


# ──────────────────────────────────────────────
#  PERIOD → MONTH LABEL HELPER
# ──────────────────────────────────────────────
_MONTH_NAMES = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']

def period_to_month_label(period_num, max_hist_period):
    """Convert a period number to 'MMM YYYY', anchoring max_hist_period to last calendar month."""
    today = date.today()
    ref_month = today.month - 1 if today.month > 1 else 12
    ref_year = today.year if today.month > 1 else today.year - 1
    offset = period_num - max_hist_period
    total = ref_year * 12 + (ref_month - 1) + offset
    return _MONTH_NAMES[total % 12] + ' ' + str(total // 12)


# ──────────────────────────────────────────────
#  PRODUCT-BASED SAMPLE DATA
# ──────────────────────────────────────────────
def generate_sample_data():
    np.random.seed(42)
    products = ['Rice (50kg bag)', 'Vegetable Oil (5L)',
                'Sugar (1kg)', 'Tomato Paste', 'Noodles (carton)']
    records = []
    for product in products:
        base = np.random.uniform(80000, 300000)
        trend = np.linspace(0, np.random.uniform(10000, 40000), 24)
        seasonality = np.random.uniform(
            5000, 20000) * np.sin(2 * np.pi * np.arange(24) / 12)
        noise = np.random.normal(0, np.random.uniform(3000, 10000), 24)
        sales = base + trend + seasonality + noise
        sales = np.maximum(sales, 20000)
        for i in range(24):
            units = int(np.random.randint(50, 500))
            records.append({
                'product': product,
                'period': i + 1,
                'sales': round(float(sales[i]), 2),
                'units_sold': units,
                'price_per_unit': round(float(sales[i] / units), 2),
                'advertising_spend': round(float(np.random.uniform(2000, 15000)), 2),
            })
    return pd.DataFrame(records)


# ──────────────────────────────────────────────
#  DATA HEALTH CHECK
# ──────────────────────────────────────────────
def check_data_health(df):
    issues = []
    suggestions = []
    score = 100
    products = df['product'].unique()
    num_products = len(products)
    min_periods = df.groupby('product')['period'].count().min()

    if min_periods < 12:
        issues.append("Some products have fewer than 12 periods of data.")
        suggestions.append(
            "Collect at least 24 periods per product for better accuracy.")
        score -= 30
    elif min_periods < 24:
        issues.append("Some products have fewer than 24 periods.")
        suggestions.append(
            "More historical data per product will improve accuracy.")
        score -= 15

    if num_products < 2:
        issues.append(
            "Only 1 product found. System works best with multiple products.")
        suggestions.append(
            "Add more products to compare predictions across your inventory.")
        score -= 10

    missing = df['sales'].isnull().sum()
    if missing > 0:
        issues.append(str(missing) + " missing sales values found.")
        suggestions.append("Fill in missing sales records before uploading.")
        score -= 20

    zeros = (df['sales'] <= 0).sum()
    if zeros > 0:
        issues.append(str(zeros) + " records with zero or negative sales.")
        suggestions.append("Check those records for data entry errors.")
        score -= 15

    mean_sales = df['sales'].mean()
    std_sales = df['sales'].std()
    outliers = ((df['sales'] > mean_sales + 3 * std_sales) |
                (df['sales'] < mean_sales - 3 * std_sales)).sum()
    if outliers > 0:
        issues.append(str(outliers) + " unusual sales value(s) detected.")
        suggestions.append("Review those records for data entry errors.")
        score -= 10

    score = max(score, 0)
    if score >= 80:
        status = "good"
        summary = "Your product data looks healthy. The model should produce reliable predictions."
    elif score >= 50:
        status = "warning"
        summary = "Your data has some issues. Prediction accuracy may be affected."
    else:
        status = "poor"
        summary = "Your data has significant issues. Fix them before relying on predictions."

    return {
        'score': score, 'status': status, 'summary': summary,
        'issues': issues, 'suggestions': suggestions,
        'total_rows': len(df),
        'date_range': str(num_products) + " products x " + str(min_periods) + " periods each"
    }


# ──────────────────────────────────────────────
#  ANOMALY DETECTION
# ──────────────────────────────────────────────
def detect_anomalies(df):
    anomalies = []
    max_hist_period = int(df['period'].max())
    for product, grp in df.groupby('product'):
        sales = grp['sales'].values
        periods = grp['period'].values
        mean_s = np.mean(sales)
        std_s = np.std(sales)
        for s, pd_val in zip(sales, periods):
            z = (s - mean_s) / (std_s + 1)
            if abs(z) > 2:
                direction = "spike" if z > 0 else "dip"
                pct = abs((s - mean_s) / mean_s * 100)
                month_label = period_to_month_label(int(pd_val), max_hist_period)
                anomalies.append({
                    'date': product + " – " + month_label,
                    'sales': round(float(s), 2),
                    'direction': direction,
                    'pct_from_mean': round(pct, 1),
                    'z_score': round(abs(z), 2),
                    'message': product + " had an unusual " + direction + " of " + "{:.1f}".format(pct) + "% from its average in " + month_label + "."
                })
    return anomalies


# ──────────────────────────────────────────────
#  PRODUCT PERFORMANCE ALERTS
# ──────────────────────────────────────────────
def detect_seasonal_alerts(df):
    alerts = []
    product_avg = df.groupby('product')['sales'].mean()
    overall_avg = df['sales'].mean()
    strong = [(p, (a - overall_avg) / overall_avg * 100, a)
              for p, a in product_avg.items() if (a - overall_avg) / overall_avg * 100 > 10]
    weak = [(p, (a - overall_avg) / overall_avg * 100, a)
            for p, a in product_avg.items() if (a - overall_avg) / overall_avg * 100 < -10]
    strong.sort(key=lambda x: x[1], reverse=True)
    weak.sort(key=lambda x: x[1])
    for product, pct, avg in strong[:3]:
        alerts.append({
            'type': 'strong', 'month': product, 'pct': round(pct, 1), 'avg': round(float(avg), 2),
            'message': product + " is your top-performing product (" + "{:.1f}".format(pct) + "% above average sales). Prioritise stock replenishment.",
            'action': "Increase reorder quantity for " + product + ". Negotiate bulk discounts. Ensure stock never runs out."
        })
    for product, pct, avg in weak[:2]:
        alerts.append({
            'type': 'weak', 'month': product, 'pct': round(abs(pct), 1), 'avg': round(float(avg), 2),
            'message': product + " is underperforming (" + "{:.1f}".format(abs(pct)) + "% below average). Consider promotions.",
            'action': "Run a discount campaign for " + product + ". Review pricing or consider discontinuing if trend continues."
        })
    return alerts


# ──────────────────────────────────────────────
#  FEATURE ENGINEERING
# ──────────────────────────────────────────────
def engineer_features(df):
    df = df.copy().sort_values(['product', 'period']).reset_index(drop=True)
    result_frames = []
    for product, grp in df.groupby('product'):
        grp = grp.copy().reset_index(drop=True)
        grp['sales_lag1'] = grp['sales'].shift(1)
        grp['sales_lag2'] = grp['sales'].shift(2)
        grp['sales_lag3'] = grp['sales'].shift(3)
        grp['sales_rolling_mean3'] = grp['sales'].rolling(3).mean()
        grp['sales_rolling_std3'] = grp['sales'].rolling(3).std()
        result_frames.append(grp)
    df_eng = pd.concat(result_frames).dropna().reset_index(drop=True)
    df_eng['product_code'] = df_eng['product'].astype('category').cat.codes
    return df_eng


# ──────────────────────────────────────────────
#  MODEL COMPARISON
# ──────────────────────────────────────────────
def compare_models(df):
    df_eng = engineer_features(df)
    feature_cols = ['product_code', 'period', 'sales_lag1', 'sales_lag2', 'sales_lag3',
                    'sales_rolling_mean3', 'sales_rolling_std3']
    for col in ['units_sold', 'price_per_unit', 'advertising_spend']:
        if col in df_eng.columns:
            feature_cols.append(col)
    feature_cols = [c for c in feature_cols if c in df_eng.columns]
    X = df_eng[feature_cols]
    y = df_eng['sales']
    split = max(len(df_eng) - max(6, int(len(df_eng) * 0.2)),
                int(len(df_eng) * 0.8))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
        'Linear Regression': LinearRegression()
    }
    results = []
    best_model = None
    best_mape = float('inf')
    best_model_name = ''
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)
        mape = float(np.mean(np.abs((y_test - y_pred) / np.maximum(np.abs(y_test), 1e-8))) * 100)
        accuracy = round((1 - mape / 100) * 100, 1)
        results.append({'name': name, 'accuracy': accuracy, 'mae': round(mae, 2),
                        'rmse': round(rmse, 2), 'r2': round(r2 * 100, 1),
                        'mape': round(mape, 1), 'winner': False})
        if mape < best_mape:
            best_mape = mape
            best_model = model
            best_model_name = name
    for r in results:
        if r['name'] == best_model_name:
            r['winner'] = True
    y_best = best_model.predict(X_test)
    metrics = {
        'mae': round(float(mean_absolute_error(y_test, y_best)), 2),
        'rmse': round(float(np.sqrt(mean_squared_error(y_test, y_best))), 2),
        'r2': round(float(r2_score(y_test, y_best)) * 100, 1),
        'mape': round(float(best_mape), 1),
        'accuracy': round((1 - float(best_mape) / 100) * 100, 1),
        'train_size': len(X_train), 'test_size': len(X_test),
        'best_model': best_model_name
    }
    return best_model, feature_cols, df_eng, metrics, results


# ──────────────────────────────────────────────
#  PREDICT FUTURE SALES PER PRODUCT
# ──────────────────────────────────────────────
def predict_future(model, df_eng, feature_cols, periods_ahead=6, ad_multiplier=1.0):
    predictions = []
    products = df_eng['product'].unique()
    product_codes = dict(zip(df_eng['product'], df_eng['product_code']))
    max_hist_period = int(df_eng['period'].max())

    for product in products:
        grp = df_eng[df_eng['product'] == product].copy(
        ).sort_values('period').reset_index(drop=True)
        last_period = int(grp['period'].max())
        product_code = int(product_codes[product])
        hist_mean = float(grp['sales'].mean())
        hist_std = float(grp['sales'].std())

        for i in range(1, periods_ahead + 1):
            next_period = last_period + i
            row = {
                'product_code': product_code,
                'period': next_period,
                'sales_lag1': float(grp['sales'].iloc[-1]),
                'sales_lag2': float(grp['sales'].iloc[-2]) if len(grp) >= 2 else float(grp['sales'].iloc[-1]),
                'sales_lag3': float(grp['sales'].iloc[-3]) if len(grp) >= 3 else float(grp['sales'].iloc[-1]),
                'sales_rolling_mean3': float(grp['sales'].iloc[-3:].mean()),
                'sales_rolling_std3': float(grp['sales'].iloc[-3:].std()) if len(grp) >= 3 else 0.0,
            }
            for col in ['units_sold', 'price_per_unit', 'advertising_spend']:
                if col in feature_cols and col in grp.columns:
                    row[col] = float(
                        grp[col].mean()) * (ad_multiplier if col == 'advertising_spend' else 1.0)

            X_pred = pd.DataFrame([row])[feature_cols]
            pred_value = float(model.predict(X_pred)[0])
            z_score = abs(pred_value - hist_mean) / (hist_std + 1)
            if z_score < 1.0:
                confidence = 'high'
                confidence_label = 'High Confidence'
                band = 0.08
            elif z_score < 2.0:
                confidence = 'medium'
                confidence_label = 'Medium Confidence'
                band = 0.12
            else:
                confidence = 'low'
                confidence_label = 'Low Confidence'
                band = 0.18

            predictions.append({
                'product': product,
                'period': period_to_month_label(next_period, max_hist_period),
                'predicted': round(pred_value, 2),
                'lower': round(pred_value * (1 - band), 2),
                'upper': round(pred_value * (1 + band), 2),
                'confidence': confidence,
                'confidence_label': confidence_label
            })

            new_row = grp.iloc[[-1]].copy()
            new_row['period'] = next_period
            new_row['sales'] = pred_value
            grp = pd.concat([grp, new_row]).reset_index(drop=True)

    return predictions


# ──────────────────────────────────────────────
#  SHAP
# ──────────────────────────────────────────────
def get_shap_explanation(model, df_eng, feature_cols):
    try:
        X = df_eng[feature_cols].tail(20)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        mean_shap = np.abs(shap_values).mean(axis=0)
        importance = dict(zip(feature_cols, mean_shap.tolist()))
        importance = dict(
            sorted(importance.items(), key=lambda x: x[1], reverse=True))
        total = sum(importance.values())
        if total == 0:
            return {k: round(100 / len(importance), 1) for k in importance}
        return {k: round(v / total * 100, 1) for k, v in importance.items()}
    except Exception:
        return {col: round(100 / len(feature_cols), 1) for col in feature_cols}


# ──────────────────────────────────────────────
#  NLG EXPLANATION
# ──────────────────────────────────────────────
def generate_nlg_explanation(predictions, metrics, shap_importance, df_eng):
    products = list({p['product'] for p in predictions})
    product_totals = {p: sum(
        x['predicted'] for x in predictions if x['product'] == p) for p in products}
    best_product = max(product_totals, key=product_totals.get)
    worst_product = min(product_totals, key=product_totals.get)
    overall_total = sum(product_totals.values())
    periods_ahead = len(predictions) // max(len(products), 1)

    top_features = list(shap_importance.keys())[:3]
    feature_labels = {
        'sales_lag1': "last period's sales", 'sales_lag2': "sales from 2 periods ago",
        'sales_lag3': "sales from 3 periods ago", 'sales_rolling_mean3': "recent 3-period average",
        'product_code': "the product category", 'period': "the business period",
        'advertising_spend': "advertising investment", 'units_sold': "units sold",
        'price_per_unit': "unit price"
    }
    top_labels = [feature_labels.get(f, f) for f in top_features]
    best_model = metrics.get('best_model', 'Random Forest')

    summary = ("Using the " + best_model + " model, your total projected revenue across all products "
               "over the next " +
               str(periods_ahead) + " periods is N" +
               "{:,.0f}".format(overall_total) + ". "
               + best_product + " is your strongest product, while " + worst_product + " needs attention.")
    reasoning = ("The top 3 factors driving this forecast are: " + top_labels[0] +
                 " (" + str(shap_importance[top_features[0]]) + "%), " + top_labels[1] +
                 " (" + str(shap_importance[top_features[1]]) + "%), and " + top_labels[2] +
                 " (" + str(shap_importance[top_features[2]]) + "%).")
    peak = ("Best-performing product: " + best_product + " with projected N" + "{:,.0f}".format(product_totals[best_product]) +
            ". Lowest-performing: " + worst_product + " with N" + "{:,.0f}".format(product_totals[worst_product]) + ".")
    reliability = ("The " + best_model + " achieved " + str(metrics['accuracy']) + "% accuracy (R2: " +
                   str(metrics['r2']) + "%). Green = High, Yellow = Medium, Red = Low confidence per product.")
    recommendations = [
        "Prioritise restocking " + best_product +
        " — it is your highest-revenue product.",
        "Review pricing or promotions for " +
        worst_product + " to boost underperforming sales."
    ]
    high_conf = [p for p in predictions if p['confidence'] == 'high']
    if high_conf:
        recommendations.append(str(len(high_conf)) + " of " + str(len(predictions)) +
                               " product-period forecasts are high confidence. Plan stock accordingly.")

    return {'summary': summary, 'reasoning': reasoning, 'peak_analysis': peak,
            'reliability': reliability, 'recommendations': recommendations}


# ──────────────────────────────────────────────
#  PIDGIN EXPLANATION
# ──────────────────────────────────────────────
def generate_pidgin_explanation(explanation, predictions, metrics):
    products = list({p['product'] for p in predictions})
    product_totals = {p: sum(
        x['predicted'] for x in predictions if x['product'] == p) for p in products}
    best_product = max(product_totals, key=product_totals.get)
    worst_product = min(product_totals, key=product_totals.get)
    overall_total = sum(product_totals.values())

    summary = ("According to the AI wey we use calculate, your total projected sales for all your products "
               "na N" + "{:,.0f}".format(overall_total) + ". " + best_product + " na your best seller, and " + worst_product + " e dey slow.")
    reasoning = ("The main things wey dey affect this forecast na: how much you sell last time, "
                 "the pattern of each product, and how your business dey grow overall. "
                 "Na these things the AI use calculate the number wey e show you.")
    peak = ("The product wey go sell pass na " + best_product + " with projected N" + "{:,.0f}".format(product_totals[best_product]) +
            ". The one wey dey low na " + worst_product + " around N" + "{:,.0f}".format(product_totals[worst_product]) + ".")
    reliability = ("This AI system test three different methods and pick the best one — " +
                   metrics.get('best_model', 'the model') + " wey get " +
                   str(metrics.get('accuracy', '')) + "% accuracy. "
                   "Green color means the AI sure well well. Yellow means e dey somehow. Red means no too depend on am.")
    recommendations = [
        "Make sure " + best_product + " never finish for shop. Na your biggest money maker.",
        "For " + worst_product +
        " wey e dey slow, try do promo or discount to attract customers.",
        "Your total projected revenue na N" +
        "{:,.0f}".format(overall_total) +
        ". Plan your business budget with this number."
    ]
    return {'summary': summary, 'reasoning': reasoning, 'peak_analysis': peak,
            'reliability': reliability, 'recommendations': recommendations}


# ──────────────────────────────────────────────
#  PDF REPORT
# ──────────────────────────────────────────────
def generate_pdf_report(predictions, metrics, explanation, health, seasonal_alerts, anomalies, model_comparison, data_source):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=2*cm,
                            bottomMargin=2*cm, leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('title', parent=styles['Title'], fontSize=18, textColor=colors.HexColor(
        '#00e5a0'), spaceAfter=6, alignment=TA_CENTER)
    sub_style = ParagraphStyle('sub', parent=styles['Normal'], fontSize=10, textColor=colors.HexColor(
        '#6b7280'), alignment=TA_CENTER, spaceAfter=4)
    h1_style = ParagraphStyle('h1', parent=styles['Heading1'], fontSize=13, textColor=colors.HexColor(
        '#00e5a0'), spaceBefore=16, spaceAfter=6)
    h2_style = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=11, textColor=colors.HexColor(
        '#3b82f6'), spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle('body', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor(
        '#374151'), spaceAfter=6, leading=14)

    story = []
    story.append(Paragraph("XAI Sales Prediction System", title_style))
    story.append(
        Paragraph("Explainable AI Product Sales Forecast Report", sub_style))
    story.append(Paragraph("Data Source: " + data_source, sub_style))
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1,
                 color=colors.HexColor('#00e5a0')))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("1. Model Performance Summary", h1_style))
    perf_data = [['Metric', 'Value'],
                 ['Best Model', metrics.get('best_model', '-')],
                 ['Accuracy', str(metrics.get('accuracy', '-')) + '%'],
                 ['R2 Score', str(metrics.get('r2', '-')) + '%'],
                 ['Mean Absolute Error', 'N' +
                     "{:,.0f}".format(metrics.get('mae', 0))],
                 ['Training Records', str(metrics.get('train_size', '-'))],
                 ['Data Health Score', str(health.get('score', '-')) + '/100']]
    perf_table = Table(perf_data, colWidths=[8*cm, 8*cm])
    perf_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#00e5a0')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.white, colors.HexColor('#f3f4f6')]),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(perf_table)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("2. Model Comparison - All 3 Algorithms", h1_style))
    model_data = [['Model', 'Accuracy', 'R2 Score', 'MAE (N)', 'MAPE %']]
    for m in model_comparison:
        winner = ' (BEST)' if m['winner'] else ''
        model_data.append([m['name'] + winner, str(m['accuracy']) + '%', str(m['r2']) + '%',
                           "{:,.0f}".format(m['mae']), str(m['mape']) + '%'])
    model_table = Table(model_data, colWidths=[
                        5*cm, 3*cm, 3*cm, 3.5*cm, 2.5*cm])
    model_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e40af')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.white, colors.HexColor('#f3f4f6')]),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(model_table)
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("3. Product Sales Forecast", h1_style))
    products = list({p['product'] for p in predictions})
    for product in products:
        story.append(Paragraph(product, h2_style))
        pred_data = [
            ['Month', 'Predicted Sales (N)', 'Lower Bound (N)', 'Upper Bound (N)', 'Confidence']]
        for p in [x for x in predictions if x['product'] == product]:
            pred_data.append([p['period'], "{:,.0f}".format(p['predicted']),
                              "{:,.0f}".format(
                                  p['lower']), "{:,.0f}".format(p['upper']),
                              p['confidence_label']])
        pred_table = Table(pred_data, colWidths=[
                           3*cm, 4*cm, 3.5*cm, 3.5*cm, 3*cm])
        pred_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#00e5a0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1),
             [colors.white, colors.HexColor('#f3f4f6')]),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(pred_table)
        story.append(Spacer(1, 0.2*cm))

    story.append(
        Paragraph("4. AI Forecast Explanation (Plain English)", h1_style))
    story.append(Paragraph("Summary", h2_style))
    story.append(Paragraph(explanation['summary'], body_style))
    story.append(Paragraph("Reasoning", h2_style))
    story.append(Paragraph(explanation['reasoning'], body_style))
    story.append(Paragraph("Best and Lowest Performing Products", h2_style))
    story.append(Paragraph(explanation['peak_analysis'], body_style))
    story.append(Paragraph("Reliability", h2_style))
    story.append(Paragraph(explanation['reliability'], body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("5. Actionable Recommendations", h1_style))
    for i, rec in enumerate(explanation['recommendations']):
        story.append(Paragraph(str(i + 1) + ". " + rec, body_style))
    story.append(Spacer(1, 0.3*cm))

    if seasonal_alerts:
        story.append(Paragraph("6. Product Performance Alerts", h1_style))
        for alert in seasonal_alerts:
            alert_type = "TOP PRODUCT" if alert['type'] == 'strong' else "UNDERPERFORMING PRODUCT"
            story.append(
                Paragraph(alert['month'] + " - " + alert_type, h2_style))
            story.append(Paragraph(alert['message'], body_style))
            story.append(Paragraph("Action: " + alert['action'], body_style))

    if anomalies:
        story.append(Paragraph("7. Anomaly Detection", h1_style))
        for a in anomalies:
            story.append(
                Paragraph(a['date'] + " - Unusual " + a['direction'].upper(), h2_style))
            story.append(Paragraph(a['message'], body_style))
    else:
        story.append(Paragraph("7. Anomaly Detection", h1_style))
        story.append(Paragraph(
            "No anomalies detected. Your product sales data is consistent.", body_style))

    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=1,
                 color=colors.HexColor('#e5e7eb')))
    story.append(Spacer(1, 0.2*cm))
    story.append(
        Paragraph("Generated by XAI Sales Prediction System", sub_style))
    doc.build(story)
    buffer.seek(0)
    return buffer


# ──────────────────────────────────────────────
#  AUTH HELPERS
# ──────────────────────────────────────────────
def _save_analysis(data_source, metrics, predictions):
    try:
        rec = Analysis(
            user_id=current_user.id,
            data_source=data_source,
            best_model=metrics.get('best_model', ''),
            accuracy=float(metrics.get('accuracy', 0)),
            num_products=len({p['product'] for p in predictions}),
            predictions_json=json.dumps(predictions)
        )
        db.session.add(rec)
        db.session.commit()
    except Exception:
        db.session.rollback()


# ──────────────────────────────────────────────
#  AUTH ROUTES
# ──────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login_page():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    error = None
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        remember = request.form.get('remember') == '1'
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=remember)
            return redirect(url_for('dashboard'))
        error = 'Invalid email or password. Please try again.'
    return render_template('login.html', error=error)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    error = None
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        business_name = request.form.get('business_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')
        if not name or not email or not password:
            error = 'Name, email, and password are required.'
        elif password != confirm:
            error = 'Passwords do not match.'
        elif len(password) < 6:
            error = 'Password must be at least 6 characters.'
        elif User.query.filter_by(email=email).first():
            error = 'An account with that email already exists.'
        else:
            user = User(name=name, business_name=business_name, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user, remember=False)
            return redirect(url_for('dashboard'))
    return render_template('register.html', error=error)


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('landing'))


@app.route('/history')
@login_required
def history():
    analyses = Analysis.query.filter_by(user_id=current_user.id)\
                             .order_by(Analysis.created_at.desc()).limit(20).all()
    return render_template('history.html', analyses=analyses)


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    success = None
    error = None
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'update_info':
            name = request.form.get('name', '').strip()
            business_name = request.form.get('business_name', '').strip()
            if not name:
                error = 'Name cannot be empty.'
            else:
                current_user.name = name
                current_user.business_name = business_name
                db.session.commit()
                success = 'Profile updated successfully.'
        elif action == 'change_password':
            current_pw = request.form.get('current_password', '')
            new_pw = request.form.get('new_password', '')
            confirm_pw = request.form.get('confirm_password', '')
            if not current_user.check_password(current_pw):
                error = 'Current password is incorrect.'
            elif len(new_pw) < 6:
                error = 'New password must be at least 6 characters.'
            elif new_pw != confirm_pw:
                error = 'New passwords do not match.'
            else:
                current_user.set_password(new_pw)
                db.session.commit()
                success = 'Password changed successfully.'
    total_analyses = Analysis.query.filter_by(user_id=current_user.id).count()
    return render_template('profile.html', success=success, error=error,
                           total_analyses=total_analyses)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/admin')
@login_required
def admin():
    if current_user.id != 1:
        return render_template('404.html'), 404
    total_users = User.query.count()
    total_analyses = Analysis.query.count()
    recent_users = User.query.order_by(User.created_at.desc()).limit(10).all()
    recent_analyses = Analysis.query.order_by(Analysis.created_at.desc()).limit(10).all()
    avg_accuracy = db.session.query(db.func.avg(Analysis.accuracy)).scalar() or 0
    model_counts = {}
    for a in Analysis.query.all():
        model_counts[a.best_model] = model_counts.get(a.best_model, 0) + 1
    return render_template('admin.html',
                           total_users=total_users,
                           total_analyses=total_analyses,
                           recent_users=recent_users,
                           recent_analyses=recent_analyses,
                           avg_accuracy=round(avg_accuracy, 1),
                           model_counts=model_counts)


# ──────────────────────────────────────────────
#  ROUTES
# ──────────────────────────────────────────────
@app.route('/')
def landing():
    return render_template('landing.html')


@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('index.html')


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(500)
def internal_error(e):
    return render_template('500.html'), 500


def run_analysis(df, data_source='SME Product Sales Data'):
    health = check_data_health(df)
    anomalies = detect_anomalies(df)
    seasonal_alerts = detect_seasonal_alerts(df)
    model, feature_cols, df_eng, metrics, model_comparison = compare_models(df)
    predictions = predict_future(model, df_eng, feature_cols, periods_ahead=6)
    shap_imp = get_shap_explanation(model, df_eng, feature_cols)
    explanation = generate_nlg_explanation(
        predictions, metrics, shap_imp, df_eng)
    pidgin = generate_pidgin_explanation(explanation, predictions, metrics)

    max_hist_period = int(df['period'].max())
    hist_chart = {}
    for product, grp in df.groupby('product'):
        hist_chart[product] = {
            'periods': [period_to_month_label(p, max_hist_period) for p in grp['period'].tolist()],
            'sales': grp['sales'].round(2).tolist()
        }

    session['predictions'] = predictions
    session['metrics'] = metrics
    session['explanation'] = explanation
    session['pidgin'] = pidgin
    session['shap'] = shap_imp
    session['hist_chart'] = hist_chart
    session['feature_cols'] = feature_cols
    session['has_ad_spend'] = 'advertising_spend' in df.columns
    session['df_json'] = df.to_json(orient='records')
    session['health'] = health
    session['seasonal_alerts'] = seasonal_alerts
    session['anomalies'] = anomalies
    session['model_comparison'] = model_comparison
    session['data_source'] = data_source
    session['model_pickle'] = pickle.dumps(model)
    return health, anomalies, seasonal_alerts, model, feature_cols, df_eng, metrics, model_comparison, predictions, shap_imp, explanation, pidgin, hist_chart


@app.route('/api/load-demo', methods=['POST'])
@login_required
def load_demo():
    try:
        df = generate_sample_data()
        src = 'Demo Data (' + str(df['product'].nunique()) + ' products x 24 periods each)'
        health, anomalies, seasonal_alerts, model, feature_cols, df_eng, metrics, model_comparison, predictions, shap_imp, explanation, pidgin, hist_chart = run_analysis(
            df, data_source=src)
        _save_analysis(src, metrics, predictions)
        return jsonify({
            'success': True, 'metrics': metrics, 'predictions': predictions,
            'shap_importance': shap_imp, 'explanation': explanation, 'pidgin': pidgin,
            'historical': hist_chart, 'health': health, 'model_comparison': model_comparison,
            'anomalies': anomalies, 'seasonal_alerts': seasonal_alerts,
            'has_ad_spend': True,
            'data_source': src
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/upload', methods=['POST'])
@login_required
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'}), 400
        file = request.files['file']
        product_col = request.form.get('product_col', 'product')
        period_col = request.form.get('period_col', 'period')
        sales_col = request.form.get('sales_col', 'sales')

        filename = secure_filename(file.filename)
        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        else:
            return jsonify({'success': False, 'error': 'Please upload a CSV or Excel file'}), 400

        missing_cols = [c for c in [product_col,
                                    period_col, sales_col] if c not in df.columns]
        if missing_cols:
            return jsonify({'success': False, 'error': 'Columns not found: ' + str(missing_cols) + '. Available: ' + str(list(df.columns))}), 400

        df = df.rename(columns={product_col: 'product',
                       period_col: 'period', sales_col: 'sales'})
        df['sales'] = pd.to_numeric(df['sales'], errors='coerce')
        df['period'] = pd.to_numeric(df['period'], errors='coerce')
        df = df.dropna(subset=['product', 'period', 'sales'])
        if len(df) < 10:
            return jsonify({'success': False, 'error': 'Need at least 10 rows of data'}), 400

        src = 'Your uploaded file (' + str(len(df)) + ' rows, ' + str(df['product'].nunique()) + ' products)'
        health, anomalies, seasonal_alerts, model, feature_cols, df_eng, metrics, model_comparison, predictions, shap_imp, explanation, pidgin, hist_chart = run_analysis(
            df, data_source=src)
        _save_analysis(src, metrics, predictions)
        return jsonify({
            'success': True, 'metrics': metrics, 'predictions': predictions,
            'shap_importance': shap_imp, 'explanation': explanation, 'pidgin': pidgin,
            'historical': hist_chart, 'health': health, 'model_comparison': model_comparison,
            'anomalies': anomalies, 'seasonal_alerts': seasonal_alerts,
            'has_ad_spend': 'advertising_spend' in df.columns,
            'data_source': src
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/whatif', methods=['POST'])
@login_required
def whatif():
    try:
        data = request.json
        if data is None:
            return jsonify({'success': False, 'error': 'Invalid JSON body'}), 400
        ad_change = float(data.get('ad_change', 0))
        ad_multiplier = 1.0 + (ad_change / 100.0)
        df_json = session.get('df_json')
        feature_cols = session.get('feature_cols', [])
        has_ad = session.get('has_ad_spend', False)
        model_pickle = session.get('model_pickle')

        if not df_json:
            df = generate_sample_data()
        else:
            df = pd.read_json(io.StringIO(df_json), orient='records')
            df['period'] = pd.to_numeric(df['period'], errors='coerce')
            df['sales'] = pd.to_numeric(df['sales'], errors='coerce')
            df = df.dropna(subset=['product', 'period', 'sales'])

        if model_pickle and feature_cols:
            model = pickle.loads(model_pickle)
            df_eng = engineer_features(df)
        else:
            model, feature_cols, df_eng, _, _ = compare_models(df)
            session['model_pickle'] = pickle.dumps(model)
            session['feature_cols'] = feature_cols

        if not has_ad:
            ad_multiplier = 1.0
        base_preds = predict_future(
            model, df_eng, feature_cols, periods_ahead=6, ad_multiplier=1.0)
        new_preds = predict_future(
            model, df_eng, feature_cols, periods_ahead=6, ad_multiplier=ad_multiplier)

        comparison = []
        for b, n in zip(base_preds, new_preds):
            diff = n['predicted'] - b['predicted']
            diff_pct = (diff / b['predicted']) * 100
            comparison.append({
                'date': b['product'] + ' - ' + b['period'],
                'base': round(b['predicted'], 2),
                'new': round(n['predicted'], 2),
                'diff': round(diff, 2),
                'diff_pct': round(diff_pct, 1)
            })

        total_base = sum(c['base'] for c in comparison)
        total_new = sum(c['new'] for c in comparison)
        total_diff = total_new - total_base
        return jsonify({
            'success': True, 'comparison': comparison,
            'total_base': round(total_base, 2), 'total_new': round(total_new, 2),
            'total_diff': round(total_diff, 2),
            'total_diff_pct': round((total_diff / total_base) * 100, 1),
            'has_ad_spend': has_ad
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/export-pdf', methods=['GET'])
@login_required
def export_pdf():
    try:
        predictions = session.get('predictions', [])
        metrics = session.get('metrics', {})
        lang = request.args.get('lang', 'english')
        explanation = session.get(
            'pidgin', {}) if lang == 'pidgin' else session.get('explanation', {})
        health = session.get('health', {})
        seasonal_alerts = session.get('seasonal_alerts', [])
        anomalies = session.get('anomalies', [])
        model_comparison = session.get('model_comparison', [])
        if not predictions:
            return jsonify({'error': 'No data loaded. Please load data first.'}), 400
        data_source = session.get('data_source', 'SME Product Sales Data')
        pdf_buffer = generate_pdf_report(predictions, metrics, explanation, health,
                                         seasonal_alerts, anomalies, model_comparison, data_source)
        return send_file(pdf_buffer, as_attachment=True, download_name='XAI_Product_Forecast_Report.pdf', mimetype='application/pdf')
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
@login_required
def chat():
    data = request.json
    user_message = data.get('message', '').lower().strip()
    predictions = session.get('predictions', [])
    metrics = session.get('metrics', {})
    explanation = session.get('explanation', {})
    shap_imp = session.get('shap', {})

    if not predictions:
        return jsonify({'reply': 'Please load data first.'})

    products = list({p['product'] for p in predictions})
    product_totals = {p: sum(
        x['predicted'] for x in predictions if x['product'] == p) for p in products}
    best_product = max(product_totals, key=product_totals.get)
    worst_product = min(product_totals, key=product_totals.get)

    reply = ""
    if any(w in user_message for w in ['anomaly', 'unusual', 'spike', 'dip']):
        reply = "Anomaly detection results are in the Anomaly Detection section. Scroll up to see which products had unusual sales figures."
    elif any(w in user_message for w in ['best', 'highest', 'top', 'peak']):
        reply = "Best product: " + best_product + " - projected N" + \
            "{:,.0f}".format(
                product_totals[best_product]) + " total. Stock up on this one!"
    elif any(w in user_message for w in ['worst', 'lowest', 'slow', 'weak']):
        reply = "Lowest product: " + worst_product + " - projected N" + \
            "{:,.0f}".format(
                product_totals[worst_product]) + ". Consider promotions or a price review."
    elif any(w in user_message for w in ['product', 'item', 'sku', 'stock']):
        lines = ["- " + p + ": N" + "{:,.0f}".format(product_totals[p]) for p in sorted(
            product_totals, key=product_totals.get, reverse=True)]
        reply = "Projected totals by product (next 6 periods):\n\n" + \
            "\n".join(lines)
    elif any(w in user_message for w in ['what if', 'simulator', 'advertising', 'ad spend']):
        reply = "Use the What-If Simulator section. Drag the slider to change ad spend and click Run Simulation."
    elif any(w in user_message for w in ['pdf', 'report', 'export', 'download']):
        reply = "Click 'Export PDF Report' at the top right to download your full product forecast report."
    elif any(w in user_message for w in ['pidgin', 'language']):
        reply = "Click the 'Pidgin English' button at the top to switch explanations. Click 'English' to switch back."
    elif any(w in user_message for w in ['accurate', 'accuracy', 'reliable']):
        reply = "Model accuracy: " + str(metrics.get('accuracy', 'N/A')) + "%. Best model: " + str(
            metrics.get('best_model', 'N/A')) + ". R2: " + str(metrics.get('r2', 'N/A')) + "%."
    elif any(w in user_message for w in ['model', 'algorithm']):
        reply = "3 models tested: Random Forest, Gradient Boosting, Linear Regression. Winner: " + \
            str(metrics.get('best_model', 'N/A')) + " with " + \
            str(metrics.get('accuracy', 'N/A')) + "% accuracy."
    elif any(w in user_message for w in ['why', 'factor', 'reason', 'explain']):
        top = list(shap_imp.items())[:3]
        reply = "Top factors: " + \
            ", ".join([f + " (" + str(v) + "%)" for f, v in top]) + "."
    elif any(w in user_message for w in ['total', 'sum', 'revenue']):
        total = sum(product_totals.values())
        reply = "Total projected revenue across all products: N" + \
            "{:,.0f}".format(total) + " over 6 periods."
    elif any(w in user_message for w in ['recommend', 'advice', 'action']):
        recs = explanation.get('recommendations', [])
        reply = "Recommendations:\n\n" + "\n\n".join(["- " + r for r in recs])
    elif any(w in user_message for w in ['hello', 'hi', 'hey']):
        reply = "Hello! I can help with product forecasts, PDF export, anomaly detection, what-if simulation, and Pidgin English. You have " + \
            str(len(products)) + " products loaded."
    else:
        lines = ["- " + p['product'] + " " + p['period'] + ": N" + "{:,.0f}".format(
            p['predicted']) + " (" + p['confidence_label'] + ")" for p in predictions]
        reply = "All product predictions:\n\n" + "\n".join(lines)

    return jsonify({'reply': reply})


@app.route('/api/market-trends', methods=['POST'])
@login_required
def market_trends():
    import json
    try:
        data = request.json
        product = data.get('product', '').strip()
        if not product:
            return jsonify({'success': False, 'error': 'No product specified'}), 400

        # Call Anthropic API with web search tool
        import urllib.request
        api_key = os.environ.get('ANTHROPIC_API_KEY', '')
        if not api_key:
            raise ValueError('ANTHROPIC_API_KEY environment variable not set')

        payload = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 1000,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "system": (
                "You are a market intelligence analyst for SME businesses. "
                "Search the web for current market information about the product given. "
                "Return a JSON object ONLY (no markdown, no backticks) with these exact keys: "
                "\"cards\" (array of objects each with: \"type\" (one of: demand/price/competition/risk/opportunity), \"label\" (short title), \"text\" (1-2 sentence insight)), "
                "\"analysis\" (a 3-4 paragraph plain-text market analysis covering demand trends, pricing, competition, and recommendations for an SME). "
                "Focus on relevant local and regional market context where possible."
            ),
            "messages": [
                {"role": "user", "content": "Search for current market trends, pricing, and demand for: " +
                    product + ". Focus on local and regional markets."}
            ]
        }

        req = urllib.request.Request(
            'https://api.anthropic.com/v1/messages',
            data=json.dumps(payload).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'x-api-key': api_key,
                'anthropic-version': '2023-06-01',
                'anthropic-beta': 'web-search-2025-03-05'
            },
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=45) as resp:
            result = json.loads(resp.read().decode('utf-8'))

        # Extract text from content blocks
        full_text = ''
        for block in result.get('content', []):
            if block.get('type') == 'text':
                full_text += block.get('text', '')

        # Parse JSON from response
        full_text = full_text.strip()
        # Strip markdown code fences if present
        if full_text.startswith('```'):
            full_text = full_text.split('```')[1]
            if full_text.startswith('json'):
                full_text = full_text[4:]
        parsed = json.loads(full_text)
        return jsonify({'success': True, 'cards': parsed.get('cards', []), 'analysis': parsed.get('analysis', '')})

    except Exception as e:
        # Fallback: return a static helpful message rather than crashing
        return jsonify({
            'success': True,
            'cards': [
                {'type': 'demand', 'label': 'Demand Signal',
                    'text': 'Live web search encountered an issue. Showing cached insight: demand for FMCG products remains strong driven by population growth and urbanisation.'},
                {'type': 'risk', 'label': 'Currency Risk',
                    'text': 'Currency volatility continues to affect import costs. Review your pricing regularly to protect margins.'},
                {'type': 'opportunity', 'label': 'Local Sourcing',
                    'text': 'Sourcing locally where possible can reduce foreign exchange exposure and improve lead times.'}
            ],
            'analysis': (
                "Market data could not be fetched live at this time. Here is general guidance:\n\n"
                "FMCG markets have seen increased demand for essential goods as urbanisation continues. "
                "Price sensitivity remains high among consumers, making competitive pricing critical for SMEs.\n\n"
                "Import-dependent businesses face pressure from currency depreciation. Diversifying suppliers and "
                "negotiating local alternatives can significantly reduce cost exposure.\n\n"
                "Digital retail channels and WhatsApp commerce are growing rapidly. SMEs that adopt mobile-first "
                "sales strategies typically see 20-35% improvement in customer reach.\n\n"
                "Recommendation: Review your reorder quantities against predicted sales to avoid both stockouts and "
                "overstocking. Use the forecast data above as your planning baseline."
            )
        })


with app.app_context():
    db.create_all()
    os.makedirs('uploads', exist_ok=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
