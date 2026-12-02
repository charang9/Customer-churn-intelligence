import os
import json
from html import escape
import streamlit as st
import streamlit.components.v1 as components
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title='Churn Intelligence', page_icon='📊', layout='wide')
API_URL = os.getenv('CHURN_API_URL', 'http://127.0.0.1:8000').rstrip('/')
# Midnight Gradient + Glassmorphism (CSS only; no extra packages)
st.markdown(r'''<style>
:root {
    color-scheme: dark;
    --ink: #eef2ff;
    --muted: #a8b3cc;
    --glass: rgba(22, 30, 52, .76);
    --line: rgba(156, 170, 255, .18);
    --accent: linear-gradient(115deg, #3b67ed, #7954d8 65%, #a855d8);
}
.stApp {
    background: radial-gradient(ellipse at 7% 0%, rgba(63, 79, 181, .23), transparent 42%),
                radial-gradient(ellipse at 96% 10%, rgba(127, 53, 166, .20), transparent 40%),
                #0a1020;
    color: var(--ink);
}
[data-testid="stHeader"] {background: transparent; color: var(--ink);}
[data-testid="stToolbar"] {color: var(--ink);}
.block-container {max-width: 1220px; padding-top: 3.5rem; padding-bottom: 2rem;}
.stApp h1, .stApp h2, .stApp h3, .stApp p,
[data-testid="stDialog"] h1, [data-testid="stDialog"] h2,
[data-testid="stDialog"] h3, [data-testid="stDialog"] p {color: var(--ink);}
[data-testid="stCaptionContainer"] p {color: var(--muted);}
.stApp hr {border-color: var(--line);}
#prediction-results {scroll-margin-top: 80px;}
.brand {display:flex; align-items:center; gap:.65rem; font-size:.82rem;
        font-weight:750; letter-spacing:.15em; color:#e1e7ff; padding-top:.3rem;}
.brand-mark {display:inline-flex; align-items:center; justify-content:center; width:34px; height:34px;
             background:var(--accent); border-radius:11px; color:white; font-size:20px; box-shadow:0 5px 20px #6257e344;}
.author {text-align:right; padding:.15rem 0;}
.author small {font-size:.64rem; color:#a8b3cc; letter-spacing:.16em; font-weight:650;}
.author strong {display:block; font-size:1rem; background:linear-gradient(100deg,#a5bfff,#d7a5ff);
                -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero {position:relative; overflow:hidden; padding:2.1rem 2rem; margin:.3rem 0 .8rem;
       background:linear-gradient(115deg,rgba(53,77,163,.23),rgba(104,58,155,.15)),var(--glass);
       border:1px solid var(--line); border-radius:24px; box-shadow:0 18px 48px #0003;
       backdrop-filter:blur(14px); animation:rise-in .45s ease-out both;}
.hero-kicker {font-size:.72rem; letter-spacing:.18em; color:#b5bfff; font-weight:750; margin-bottom:.65rem;}
.hero h1 {font-size:clamp(1.8rem,4vw,3rem); line-height:1.15; margin:0 0 .7rem; letter-spacing:-.045em;}
.hero p {font-size:1rem; color:#b9c4dd; margin:0; max-width:620px;}
[data-testid="stMetric"] {background:linear-gradient(145deg,rgba(95,111,210,.10),rgba(132,78,180,.06)),var(--glass);
    border:1px solid var(--line); padding:1.1rem 1.2rem; border-radius:17px;
    backdrop-filter:blur(12px); box-shadow:0 10px 30px #0002; transition:transform .2s,border-color .2s;}
[data-testid="stMetric"]:hover {transform:translateY(-2px); border-color:#8195ed88;}
[data-testid="stMetricLabel"] p {color:var(--muted); font-size:.82rem;}
[data-testid="stMetricValue"] {color:var(--ink);}
.stButton button, .stFormSubmitButton button {
    border:1px solid #8296f04d; border-radius:12px; min-height:44px; font-weight:650;
    transition:transform .2s,box-shadow .2s,filter .2s;}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background:var(--accent); background-size:160% 100%; color:#fff !important;
    box-shadow:0 5px 22px #6558df3b; animation:gradient-shift 5s ease infinite;}
.stButton button[kind="secondary"] {background:#202b47;color:var(--ink);}
.stButton button:hover, .stFormSubmitButton button:hover {transform:translateY(-1px); box-shadow:0 7px 24px #7162ed55; filter:brightness(1.12);}
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible {outline:2px solid #b3c2ff;outline-offset:3px;}
/* Native Streamlit tabs: gradient active tab, smooth panel entrance. */
.stTabs [data-baseweb="tab-list"] {gap:6px; padding:5px; background:#141d33;
    border:1px solid var(--line); border-radius:14px; margin-bottom:1rem; flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {height:auto; min-height:42px; border-radius:10px; padding:.55rem .95rem;
    color:var(--muted); background:transparent; transition:background .2s,color .2s,transform .2s;}
.stTabs [data-baseweb="tab"] p {color:inherit; font-size:.85rem; font-weight:650;}
.stTabs [data-baseweb="tab"]:hover {background:#344261; color:white;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {background:var(--accent); color:white;
    box-shadow:0 4px 16px #6657d94d;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
.stTabs [role="tabpanel"]:not([hidden]) {animation:rise-in .28s ease-out both;}
/* Dialog and form fields */
[data-testid="stDialog"] [role="dialog"], [data-baseweb="modal"] [role="dialog"] {
    background:linear-gradient(140deg,#1d2948,#141b30 65%,#242044); color:var(--ink);
    border:1px solid #8897e450; border-radius:20px; box-shadow:0 25px 100px #0009;
    animation:dialog-in .25s ease-out both;}
[data-testid="stDialog"] [data-testid="stForm"] {border:0; padding:0;}
[data-testid="stDialog"] button[aria-label="Close"] {color:var(--ink);}
[data-testid="stWidgetLabel"] p {color:#d9e2f7; font-size:.85rem;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {
    background:#111a2e !important; color:var(--ink) !important; border-color:#51608366; border-radius:9px;}
[data-baseweb="select"] input, [data-baseweb="input"] input {color:var(--ink) !important;}
[data-baseweb="select"] svg {color:#b7c5ef;}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {background:#1a2540;color:var(--ink);}
[data-baseweb="popover"] [role="option"] {background:#1a2540;color:var(--ink);}
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [role="option"][aria-selected="true"] {background:#334574;color:white;}
[data-testid="stNumberInput"] button {background:#243354; color:var(--ink); border-color:#51608366;}
[data-testid="stExpander"] details {background:var(--glass); border:1px solid var(--line); border-radius:16px;}
[data-testid="stExpander"] summary {color:var(--ink);}
[data-testid="stExpander"] summary:hover {background:#25314d; border-radius:15px;}
[data-testid="stPlotlyChart"] {background:var(--glass); border:1px solid var(--line); border-radius:17px; padding:8px;}
.empty-state {padding:2.2rem 1rem; text-align:center; background:var(--glass); border:1px dashed #8296e64d;
    border-radius:18px; color:var(--muted);}
.empty-state strong {display:block; color:#e1e7ff; font-size:1.05rem; margin:.45rem 0;}
.empty-icon {font-size:1.6rem; color:#a8b5ff;}
/* Interactive technology showcase */
.tech-intro {color:var(--muted); font-size:.84rem; margin:0 0 1rem;}
.tech-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; align-items:start;}
.tech-card {position:relative; min-width:0; overflow:hidden; border:1px solid #7182c64d;
    border-radius:15px; background:linear-gradient(145deg,#293558b3,#1b233bc9); color:var(--ink);
    box-shadow:0 8px 20px #0002; transition:transform .2s,border-color .2s,box-shadow .2s;}
.tech-card:hover,.tech-card:focus-within,.tech-card[open] {transform:translateY(-3px); border-color:#aa99ff;
    box-shadow:0 0 0 1px #8c79f04d,0 8px 24px #7559ed40;}
.tech-card summary {position:relative; list-style:none; cursor:pointer; text-align:center;
    min-height:126px; padding:14px 8px 12px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:7px;}
.tech-card summary::-webkit-details-marker {display:none;}
.tech-card summary:focus-visible {outline:2px solid #b9baff; outline-offset:-3px; border-radius:14px;}
.tech-logo {display:grid; place-items:center; width:36px; height:36px; border-radius:10px;
    background:#111a30; color:#c9d5ff; font-size:12px; font-weight:750; letter-spacing:-.03em;}
.tech-logo img {width:27px;height:27px; object-fit:contain;}
.tech-name {font-size:.87rem; font-weight:700; color:#f0f3ff; overflow-wrap:anywhere;}
.tech-category {color:#adb9d8; font-size:.67rem; line-height:1.3;}
.tech-hover {position:absolute; inset:0; padding:10px; display:flex; flex-direction:column;
    align-items:center; justify-content:center; gap:5px; background:linear-gradient(145deg,#304785,#51346d);
    color:#f5f6ff; font-size:.73rem; line-height:1.4; opacity:0; transform:translateY(8px);
    transition:opacity .2s,transform .2s; pointer-events:none;}
.tech-hover strong {font-size:.83rem;color:white;}
@media (hover:hover) {.tech-card:not([open]):hover .tech-hover {opacity:1;transform:none;}}
.tech-card:not([open]) summary:focus-visible .tech-hover {opacity:1;transform:none;}
.tech-expanded {padding:0 12px 14px;color:#dce5ff;font-size:.78rem;line-height:1.5; text-align:left;}
.tech-card[open] summary {min-height:110px;}
@media(max-width:620px) {.tech-grid {grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;} .tech-card summary {min-height:115px;}}
@media(max-width:340px) {.tech-grid {grid-template-columns:1fr;}}

@keyframes rise-in {from {opacity:0;transform:translateY(6px);} to {opacity:1;transform:translateY(0);}}
@keyframes dialog-in {from {opacity:0;transform:translateY(8px) scale(.985);} to {opacity:1;transform:translateY(0) scale(1);}}
@keyframes gradient-shift {0%,100% {background-position:0% 50%;} 50% {background-position:100% 50%;}}
@media (max-width:640px) {.block-container {padding-top:2.5rem;} .hero {padding:1.4rem;}
    .author {text-align:left;} .stTabs [data-baseweb="tab"] {padding:.45rem .6rem;}}
@media (prefers-reduced-motion:reduce) {*, *::before,*::after {animation:none !important;transition:none !important;}}
</style>''', unsafe_allow_html=True)


def style_chart(fig):
    """Match both Plotly charts to the dark glass dashboard."""
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#e2e8ff'))
    return fig

if 'result' not in st.session_state:
    st.session_state.result = None

# Five illustrative customer profiles (not actual customer records).
# Sample 1 matches the previously tested project input.
SAMPLE_CUSTOMERS = {
    'Sample 1 · New fiber customer': dict(
        gender='Male', SeniorCitizen=0, Partner='No', Dependents='No', tenure=3,
        PhoneService='Yes', MultipleLines='No', InternetService='Fiber optic',
        OnlineSecurity='No', OnlineBackup='No', DeviceProtection='No',
        TechSupport='No', StreamingTV='Yes', StreamingMovies='Yes',
        Contract='Month-to-month', PaperlessBilling='Yes', PaymentMethod='Electronic check',
        MonthlyCharges=95.0, TotalCharges=285.0),
    'Sample 2 · Long-term family customer': dict(
        gender='Female', SeniorCitizen=0, Partner='Yes', Dependents='Yes', tenure=60,
        PhoneService='Yes', MultipleLines='Yes', InternetService='DSL',
        OnlineSecurity='Yes', OnlineBackup='Yes', DeviceProtection='Yes',
        TechSupport='Yes', StreamingTV='Yes', StreamingMovies='Yes',
        Contract='Two year', PaperlessBilling='Yes', PaymentMethod='Bank transfer (automatic)',
        MonthlyCharges=85.0, TotalCharges=5100.0),
    'Sample 3 · DSL annual plan': dict(
        gender='Male', SeniorCitizen=0, Partner='Yes', Dependents='No', tenure=18,
        PhoneService='Yes', MultipleLines='No', InternetService='DSL',
        OnlineSecurity='Yes', OnlineBackup='No', DeviceProtection='No',
        TechSupport='Yes', StreamingTV='No', StreamingMovies='Yes',
        Contract='One year', PaperlessBilling='No', PaymentMethod='Credit card (automatic)',
        MonthlyCharges=65.0, TotalCharges=1170.0),
    'Sample 4 · Phone-only customer': dict(
        gender='Female', SeniorCitizen=1, Partner='No', Dependents='No', tenure=36,
        PhoneService='Yes', MultipleLines='No', InternetService='No',
        OnlineSecurity='No internet service', OnlineBackup='No internet service',
        DeviceProtection='No internet service', TechSupport='No internet service',
        StreamingTV='No internet service', StreamingMovies='No internet service',
        Contract='One year', PaperlessBilling='No', PaymentMethod='Mailed check',
        MonthlyCharges=20.0, TotalCharges=720.0),
    'Sample 5 · Internet-only new customer': dict(
        gender='Female', SeniorCitizen=0, Partner='No', Dependents='No', tenure=1,
        PhoneService='No', MultipleLines='No phone service', InternetService='DSL',
        OnlineSecurity='No', OnlineBackup='Yes', DeviceProtection='No',
        TechSupport='No', StreamingTV='No', StreamingMovies='No',
        Contract='Month-to-month', PaperlessBilling='Yes', PaymentMethod='Electronic check',
        MonthlyCharges=35.0, TotalCharges=35.0),
}
FEATURES = tuple(next(iter(SAMPLE_CUSTOMERS.values())))
SAMPLE_KEY = 'customer_sample_choice'


def field_key(feature):
    return f'customer_input_{feature}'


def clear_customer_form():
    # Called before widgets are created, or as a widget callback.
    st.session_state[SAMPLE_KEY] = None
    for feature in FEATURES:
        st.session_state[field_key(feature)] = None


def autofill_customer():
    # Runs before the dialog rerenders. All 19 widgets remain editable.
    profile = SAMPLE_CUSTOMERS.get(st.session_state.get(SAMPLE_KEY), {})
    for feature in FEATURES:
        st.session_state[field_key(feature)] = profile.get(feature)


def select_feature(feature, label, options, **kwargs):
    return st.selectbox(label, options, index=None, placeholder='Select an option',
                        key=field_key(feature), **kwargs)


def number_feature(feature, label, **kwargs):
    return st.number_input(label, value=None, placeholder='Enter value',
                           key=field_key(feature), **kwargs)


def validate_customer(data):
    missing = [feature for feature in FEATURES if data.get(feature) is None]
    if missing:
        return 'Please complete all 19 fields. Missing: ' + ', '.join(missing)
    if (data['PhoneService'] == 'No') != (data['MultipleLines'] == 'No phone service'):
        return 'Phone service and multiple lines must be consistent.'
    addons = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    if any((data['InternetService'] == 'No') != (data[f] == 'No internet service') for f in addons):
        return 'Internet service and internet add-ons must be consistent.'
    if data['tenure'] == 0 and data['TotalCharges'] != 0:
        return 'For zero tenure, enter zero total charges, as in the training data.'
    return None


@st.dialog('Enter Customer Details', width='large')
def customer_dialog():
    st.caption('Enter details manually or select a sample to fill all 19 fields. You can edit any value before predicting.')
    a, b = st.columns([3, 1])
    with a:
        st.selectbox('Load sample customer (optional)', list(SAMPLE_CUSTOMERS),
                     index=None, placeholder='Choose one of 5 sample customers',
                     key=SAMPLE_KEY, on_change=autofill_customer)
    with b:
        st.write('')
        st.button('Clear all', on_click=clear_customer_form, use_container_width=True)
    if st.session_state.get(SAMPLE_KEY):
        st.caption('Sample loaded. Any field may be edited. Choosing another sample replaces all fields.')
    st.caption('Samples are illustrative, not actual customer records. Charges are in USD.')

    # Native widgets outside st.form allow immediate autofill and live editing.
    # No API call is made until Generate Prediction is clicked.
    customer, services, billing = st.tabs(['Customer', 'Services', 'Billing'])
    with customer:
        a,b = st.columns(2)
        with a:
            select_feature('gender', 'Gender', ['Male','Female'])
            select_feature('SeniorCitizen', 'Senior citizen', [0,1], format_func=lambda x: 'Yes' if x == 1 else 'No')
            select_feature('Partner', 'Partner', ['No','Yes'])
        with b:
            select_feature('Dependents', 'Dependents', ['No','Yes'])
            number_feature('tenure', 'Tenure (months)', min_value=0, max_value=72, step=1)
    with services:
        a,b = st.columns(2)
        opts = ['No','Yes','No internet service']
        with a:
            select_feature('PhoneService', 'Phone service', ['Yes','No'])
            select_feature('MultipleLines', 'Multiple lines', ['No','Yes','No phone service'])
            select_feature('InternetService', 'Internet service', ['Fiber optic','DSL','No'])
            select_feature('OnlineSecurity', 'Online security', opts)
            select_feature('OnlineBackup', 'Online backup', opts)
        with b:
            select_feature('DeviceProtection', 'Device protection', opts)
            select_feature('TechSupport', 'Tech support', opts)
            select_feature('StreamingTV', 'Streaming TV', opts)
            select_feature('StreamingMovies', 'Streaming movies', opts)
    with billing:
        select_feature('Contract', 'Contract', ['Month-to-month','One year','Two year'])
        select_feature('PaperlessBilling', 'Paperless billing', ['Yes','No'])
        select_feature('PaymentMethod', 'Payment method', ['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'])
        a,b = st.columns(2)
        with a:
            number_feature('MonthlyCharges', 'Monthly charges ($)', min_value=0.0, step=0.01, format='%.2f')
        with b:
            number_feature('TotalCharges', 'Total charges ($)', min_value=0.0, step=0.01, format='%.2f')
    data = {feature: st.session_state.get(field_key(feature)) for feature in FEATURES}
    completed = sum(value is not None for value in data.values())
    st.progress(completed / len(FEATURES), text=f'{completed} of {len(FEATURES)} fields completed')
    if st.button('Generate Prediction', type='primary', use_container_width=True):
        error = validate_customer(data)
        if error:
            st.error(error)
            return
        try:
            with st.spinner('Analyzing customer...'):
                response = requests.post(f'{API_URL}/predict', json=data, timeout=30)
                response.raise_for_status()
                result = response.json()
                for key in ['churn_probability','prediction','risk_level','top_factors']:
                    if key not in result:
                        raise ValueError(f'Missing response field: {key}')
            st.session_state.result = result
            st.session_state.customer = data
            st.session_state.pop("ai_recommendations", None)
            # Request a one-time scroll after the dialog closes.
            st.session_state.scroll_to_results = True
            st.session_state.scroll_revision = st.session_state.get("scroll_revision", 0) + 1
            st.rerun()
        except (requests.RequestException, ValueError) as e:
            st.error(f'Prediction failed: {e}')

# Implemented technology stack. Text badges are used where no reliable icon is available.
TECHNOLOGIES = [
    ('Ollama', 'Local AI', 'Runs the language model locally.', 'ollama', 'A78BFA', 'OL'),
    ('Qwen2.5', 'Generative AI', 'Generates customer retention suggestions.', '', 'A78BFA', 'QW'),
    ('Python', 'Programming', 'Core language for data preparation, machine learning, API and dashboard.', 'python', 'A9CFFF', 'Py'),
    ('MySQL', 'Database', 'Stores the 7,043 historical telecom customer records.', 'mysql', '77C9F3', 'SQL'),
    ('Pandas', 'Data processing', 'Cleans data and builds DataFrames for training and predictions.', 'pandas', 'B8A9FF', 'Pd'),
    ('NumPy', 'Numerical computing', 'Supports numerical arrays and calculations in the machine learning stack.', 'numpy', '8DBCFB', 'Np'),
    ('Scikit-learn', 'Machine learning', 'Preprocesses features, splits data, trains baseline models and evaluates results.', 'scikitlearn', 'FFB56B', 'SK'),
    ('XGBoost', 'Prediction', 'The selected gradient-boosted tree model estimates customer churn risk.', None, None, 'XGB'),
    ('SHAP', 'Explainable AI', 'Explains which model features push individual predictions higher or lower.', None, None, 'SHAP'),
    ('FastAPI', 'Backend API', 'Exposes the prediction endpoint and returns risk and SHAP factors as JSON.', 'fastapi', '67E8C6', 'API'),
    ('Streamlit', 'Dashboard', 'Builds the interactive customer form, result views and project documentation.', 'streamlit', 'FF8585', 'St'),
    ('Plotly', 'Visualization', 'Displays the interactive churn gauge and signed SHAP contribution chart.', 'plotly', 'B6A4FF', 'Pl'),
    ('SQLAlchemy', 'Data access', 'Creates the Python database engine used to read customer data from MySQL.', 'sqlalchemy', 'F1A2A2', 'SA'),
    ('PyMySQL', 'Database driver', 'Allows SQLAlchemy to communicate with the MySQL database.', None, None, 'PM'),
    ('Joblib', 'Model storage', 'Saves and loads the fitted preprocessing pipeline, model and threshold.', None, None, 'JL'),
    ('Uvicorn', 'API server', 'Runs the FastAPI application and handles HTTP requests.', None, None, 'UV'),
    ('Pydantic', 'API schema', 'Defines the customer input schema and validates incoming field types.', 'pydantic', 'FF9ACA', 'Pyd'),
    ('Requests', 'HTTP client', 'Sends customer data from Streamlit to FastAPI and receives predictions.', None, None, 'HTTP'),
    ('HTML', 'UI structure', 'Structures custom dashboard headings, cards and technology showcase.', 'html5', 'FFAA7A', 'HTML'),
    ('CSS', 'UI design', 'Adds gradients, glass effects, responsive layouts and hover animations.', None, None, 'CSS'),
    ('JavaScript', 'Interaction', 'Requests smooth scrolling to prediction results after a successful submission.', 'javascript', 'F7DF1E', 'JS'),
]


def technology_cards():
    """Render self-contained hover cards with native click/tap disclosure."""
    cards = []
    for name, category, description, slug, color, initials in TECHNOLOGIES:
        n, c, d, badge = map(escape, (name, category, description, initials))
        if slug:
            # Optional externally hosted logo. Alt text remains if the CDN is blocked.
            logo = f'<img src="https://cdn.simpleicons.org/{slug}/{color}" alt="{badge}" loading="lazy">'
        else:
            logo = badge
        cards.append(
            f'<details class="tech-card"><summary aria-label="{n}: {d}">'
            f'<span class="tech-logo">{logo}</span>'
            f'<span class="tech-name">{n}</span><span class="tech-category">{c}</span>'
            f'<span class="tech-hover" aria-hidden="true"><strong>{n}</strong><span>{d}</span></span>'
            f'</summary><div class="tech-expanded">{d}</div></details>'
        )
    st.markdown('<div class="tech-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


@st.dialog('Technologies Used', width='large')
def technologies_dialog():
    st.caption('Explore the technologies powering this project. Hover over a card for a short description, or click/tap to expand it.')
    technology_cards()
    st.caption('Includes local GenAI integration; cloud deployment is pending.')



def history_payload(path):
    response = requests.get(f'{API_URL}{path}', timeout=30)
    response.raise_for_status()
    return response.json()


def decode_saved(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


@st.dialog('Prediction Analytics & History', width='large')
def analytics_dialog():
    st.caption('Live saved prediction records from MySQL via FastAPI. Each record represents a prediction, not necessarily a unique customer.')
    st.button('Refresh history', key='refresh_history')
    try:
        payload = history_payload('/history')
        if isinstance(payload, dict):
            records = next((payload[k] for k in ('history', 'records', 'predictions', 'data', 'results', 'prediction_history') if isinstance(payload.get(k), list)), None)
        else:
            records = payload
        if not isinstance(records, list):
            raise ValueError('Unexpected history response format')
        if not records:
            st.info('No saved predictions yet. Generate a customer prediction first.')
            return
        history = pd.DataFrame(records)
        required = {'prediction_id', 'churn_probability', 'risk_level', 'created_at'}
        if not required.issubset(history.columns):
            raise ValueError('History response is missing required columns')
        history['churn_probability'] = pd.to_numeric(history['churn_probability'], errors='coerce')
        history['created_at'] = pd.to_datetime(history['created_at'], errors='coerce')
    except (requests.RequestException, ValueError, TypeError) as exc:
        st.error(f'Unable to load prediction history: {exc}')
        return

    overview, saved, details = st.tabs(['Overview & Analytics', 'Prediction History', 'Customer Details'])
    colors = {'High Risk':'#ef4444', 'Medium Risk':'#f59e0b', 'Low Risk':'#22c55e'}
    with overview:
        a,b = st.columns(2)
        a.metric('Total predictions', len(history))
        avg = history['churn_probability'].mean()
        b.metric('Average churn probability', f'{avg:.2f}%' if pd.notna(avg) else 'N/A')
        for col, risk in zip(st.columns(3), colors):
            col.metric(risk, int(history['risk_level'].eq(risk).sum()))
        counts = history['risk_level'].fillna('Unknown').value_counts().rename_axis('Risk').reset_index(name='Predictions')
        fig = px.pie(counts, names='Risk', values='Predictions', hole=.55, color='Risk', color_discrete_map=colors, title='Risk distribution')
        st.plotly_chart(style_chart(fig), use_container_width=True, theme=None, key='history_risk_chart')
        daily = history.dropna(subset=['created_at']).groupby(history['created_at'].dt.date).size().rename('Predictions').reset_index()
        if not daily.empty:
            fig = px.bar(daily, x='created_at', y='Predictions', title='Daily prediction activity', labels={'created_at':'Date'})
            st.plotly_chart(style_chart(fig), use_container_width=True, theme=None, key='history_daily_chart')
        st.caption('These are model predictions, not observed churn outcomes. Analytics cover records returned by the history endpoint.')
    with saved:
        risk_filter = st.multiselect('Risk level', sorted(history['risk_level'].dropna().unique().tolist()), key='history_risk_filter')
        search = st.text_input('Search prediction ID', key='history_id_filter').strip()
        filtered = history.copy()
        if risk_filter:
            filtered = filtered[filtered['risk_level'].isin(risk_filter)]
        if search:
            filtered = filtered[filtered['prediction_id'].astype(str).str.contains(search, regex=False)]
        dates = history['created_at'].dropna()
        if not dates.empty:
            bounds = st.date_input('Date range', value=(dates.min().date(), dates.max().date()), key='history_dates')
            if isinstance(bounds, (tuple,list)) and len(bounds)==2:
                filtered = filtered[filtered['created_at'].dt.date.between(bounds[0], bounds[1])]
        filtered = filtered.sort_values('created_at', ascending=False)
        columns = [c for c in ['prediction_id','churn_probability','prediction','risk_level','created_at'] if c in filtered]
        st.dataframe(filtered[columns], hide_index=True, use_container_width=True)
        st.download_button('Download filtered history (CSV)', filtered.to_csv(index=False).encode('utf-8'), 'prediction_history.csv', 'text/csv', key='history_download')
    with details:
        ids = history['prediction_id'].dropna().unique().tolist()
        if not ids:
            st.info('No prediction IDs available.')
            return
        selected = st.selectbox('Select prediction ID', ids, key='history_selected_id')
        try:
            record = history_payload(f'/history/{selected}')
            if isinstance(record, dict):
                record = next((record[k] for k in ('record','prediction','data','history','result') if isinstance(record.get(k), dict)), record)
            if not isinstance(record, dict):
                raise ValueError('Unexpected individual history response')
            a,b = st.columns(2)
            a.metric('Churn probability', f"{float(record['churn_probability']):.2f}%")
            b.metric('Risk level', record['risk_level'])
            st.write('**Prediction:**', record.get('prediction', 'Unavailable'))
            st.write('**Saved at:**', record.get('created_at', 'Unavailable'))
            st.subheader('Customer input details')
            customer = decode_saved(record.get('customer_details', record.get('customer')))
            if isinstance(customer, dict):
                st.dataframe(pd.DataFrame(list(customer.items()), columns=['Feature','Value']).astype(str), hide_index=True, use_container_width=True)
            else:
                st.write(customer or 'No saved customer details.')
            st.subheader('SHAP explanations')
            factors = decode_saved(record.get('shap_factors', record.get('top_factors')))
            if isinstance(factors, list) and factors:
                frame = pd.DataFrame(factors)
                st.dataframe(frame, hide_index=True, use_container_width=True)
                if {'feature','shap_value','impact'}.issubset(frame.columns):
                    fig = px.bar(frame, x='shap_value', y='feature', color='impact', orientation='h', color_discrete_map={'Increases churn risk':'#ef4444','Decreases churn risk':'#22c55e','No impact':'#94a3b8'}, labels={'shap_value':'SHAP contribution (log-odds)'})
                    st.plotly_chart(style_chart(fig), use_container_width=True, theme=None, key='history_shap_chart')
            else:
                st.write(factors or 'No saved SHAP explanations.')
            st.caption('SHAP explains model contributions, not causes.')
            st.subheader('Saved AI retention recommendations')
            recommendations = record.get('ai_recommendations')
            if recommendations:
                st.markdown(str(recommendations))
                st.caption('AI suggestions require business review.')
            else:
                st.info('No AI recommendations saved for this prediction.')
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            st.error(f'Unable to load prediction details: {exc}')


# Main dashboard header and hero
@st.dialog('Bulk Prediction', width='large')
def bulk_dialog():
    st.caption('Upload 1–1,000 customers. Batch results are not saved to MySQL and do not include individual SHAP or GenAI recommendations.')
    template = pd.DataFrame(list(SAMPLE_CUSTOMERS.values()), columns=FEATURES)
    st.download_button('Download sample CSV', template.to_csv(index=False), 'sample_customers.csv', 'text/csv', key='bulk_template')
    uploaded = st.file_uploader('Upload customer CSV', type=['csv'], key='bulk_upload')
    if uploaded is None:
        return
    import hashlib
    fingerprint = hashlib.sha256(uploaded.getvalue()).hexdigest()
    if st.session_state.get('bulk_fingerprint') != fingerprint:
        st.session_state['bulk_fingerprint'] = fingerprint
        st.session_state.pop('bulk_result', None)
    try:
        df = pd.read_csv(uploaded, encoding='utf-8-sig', keep_default_na=False)
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            raise ValueError('Missing columns: ' + ', '.join(missing))
        if not 1 <= len(df) <= 1000:
            raise ValueError('Upload between 1 and 1,000 customer rows.')
        data = df[list(FEATURES)].copy()
        for f in FEATURES:
            if f not in ('SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges'):
                data[f] = data[f].astype(str).str.strip()
        for f in ('SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges'):
            data[f] = pd.to_numeric(data[f], errors='raise')
            if not data[f].map(lambda x: float('-inf') < x < float('inf')).all():
                raise ValueError(f'{f} must contain finite numbers.')
        for f in ('SeniorCitizen', 'tenure'):
            if not (data[f] % 1 == 0).all():
                raise ValueError(f'{f} must contain whole numbers.')
            data[f] = data[f].astype(int)
        records = data.to_dict('records')
        for i, record in enumerate(records, 1):
            if any(v == '' for v in record.values()):
                raise ValueError(f'Row {i}: empty field.')
            error = validate_customer(record)
            if error:
                raise ValueError(f'Row {i}: {error}')
    except Exception as exc:
        st.error(f'Invalid CSV: {exc}')
        return
    st.caption(f'{len(data)} customer rows ready for API validation.')
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    if st.button('Run Bulk Prediction', type='primary', key='bulk_run'):
        st.session_state.pop('bulk_result', None)
        try:
            with st.spinner('Predicting customer churn...'):
                response = requests.post(f'{API_URL}/bulk-predict', json={'customers': records}, timeout=120)
                if not response.ok:
                    st.error(f'API error {response.status_code}')
                    st.write(response.text)
                else:
                    st.session_state['bulk_result'] = response.json()
        except requests.RequestException as exc:
            st.error(f'Could not connect to FastAPI: {exc}')
    result = st.session_state.get('bulk_result')
    if not result:
        return
    a, b = st.columns(2)
    a.metric('Total predictions', result['total_predictions'])
    b.metric('Average churn probability', f"{result['average_churn_probability']:.2f}%")
    colors = {'High Risk':'#ef4444', 'Medium Risk':'#f59e0b', 'Low Risk':'#22c55e'}
    for col, risk in zip(st.columns(3), colors):
        col.metric(risk, result['risk_counts'][risk])
    counts = pd.DataFrame(list(result['risk_counts'].items()), columns=['Risk','Count'])
    fig = px.bar(counts, x='Risk', y='Count', color='Risk', color_discrete_map=colors)
    fig.update_layout(template='plotly_dark', showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True, key='bulk_chart')
    output = pd.DataFrame(result['results'])
    if 'customerID' in df.columns:
        output.insert(1, 'customerID', output['row_number'].map(dict(enumerate(df['customerID'], 1))))
    selected = st.multiselect('Filter risk levels', list(colors), default=list(colors), key='bulk_filter')
    filtered = output[output['risk_level'].isin(selected)].sort_values('churn_probability', ascending=False)
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button('Download all prediction results', output.to_csv(index=False), 'bulk_predictions.csv', 'text/csv', key='bulk_download')


left, right = st.columns([3, 2])
left.markdown('<div class="brand"><span class="brand-mark">◈</span> CHURN INTELLIGENCE</div>', unsafe_allow_html=True)
right.markdown('<div class="author"><small>DEVELOPED BY</small><strong>Gorijala Chandra Charan</strong></div>', unsafe_allow_html=True)
st.markdown('''<div class="hero">
    <div class="hero-kicker">AI &amp; MACHINE LEARNING / TELECOM ANALYTICS</div>
    <h1>Customer Retention Intelligence</h1>
    <p>Predict customer churn. Understand risk. Make informed retention decisions.</p>
</div>''', unsafe_allow_html=True)
enter_col, tech_col, analytics_col, bulk_col = st.columns([1.4, 1.3, 1.4, 1.2])
open_customer = enter_col.button('＋ Enter Customer Details', type='primary', use_container_width=True)
open_technology = tech_col.button('Technologies Used', use_container_width=True)
open_analytics = analytics_col.button('Prediction Analytics', use_container_width=True)
open_bulk = bulk_col.button('Bulk Prediction', use_container_width=True)
if open_customer:
    clear_customer_form()
    customer_dialog()
elif open_technology:
    technologies_dialog()
elif open_analytics:
    analytics_dialog()
elif open_bulk:
    bulk_dialog()
a,b,c = st.columns(3)
a.metric('Dataset customers','7,043')
b.metric('Input features','19')
c.metric('Recorded test ROC-AUC','0.8438')
st.divider()
st.header('Customer Risk Analysis', anchor='prediction-results')
result = st.session_state.result
if result is None:
    st.markdown('<div class="empty-state"><span class="empty-icon">◈</span><strong>No prediction yet</strong>Enter customer details to generate a personalized risk analysis.</div>', unsafe_allow_html=True)
else:
    p = float(result['churn_probability'])
    risk = result['risk_level']
    a,b,c = st.columns(3)
    a.metric('Churn probability',f'{p:.2f}%')
    b.metric('Non-churn probability',f'{100-p:.2f}%')
    c.metric('Risk level',risk)
    st.write('**Prediction:** ' + result['prediction'])
    if risk == 'High Risk': st.error('High predicted risk — prioritize customer review.')
    elif risk == 'Medium Risk': st.warning('Medium predicted risk — monitor customer.')
    else: st.success('Low predicted risk.')
    a,b = st.columns([1,2])
    with a:
        fig = go.Figure(go.Indicator(mode='gauge+number', value=p, number={'suffix':'%','valueformat':'.2f'}, gauge={'axis':{'range':[0,100]},'bar':{'color':'#818cf8'},'steps':[{'range':[0,30],'color':'#166534'},{'range':[30,60],'color':'#92400e'},{'range':[60,100],'color':'#991b1b'}]}))
        fig.update_layout(height=300,margin=dict(l=25,r=25,t=30,b=15))
        st.plotly_chart(style_chart(fig),use_container_width=True,theme=None)
    with b:
        df = pd.DataFrame(result['top_factors'])
        if not df.empty:
            df['feature'] = df['feature'].str.replace('cat__','',regex=False).str.replace('num__','',regex=False).str.replace('_',': ',regex=False)
            fig = px.bar(df,x='shap_value',y='feature',color='impact',orientation='h',color_discrete_map={'Increases churn risk':'#ef4444','Decreases churn risk':'#22c55e','No impact':'#94a3b8'},labels={'shap_value':'SHAP contribution (log-odds)','feature':'','impact':'Impact'},title='Top factors influencing churn')
            fig.update_xaxes(zeroline=True, zerolinecolor='#a8b3cc', gridcolor='rgba(155,170,220,.13)')
            fig.update_layout(height=320,yaxis={'categoryorder':'array','categoryarray':df['feature'].tolist(),'autorange':'reversed'},legend=dict(orientation='h',y=-0.3),margin=dict(l=10,r=10,t=45,b=40))
            st.plotly_chart(style_chart(fig),use_container_width=True,theme=None)
    st.caption('Model estimates, not guarantees. SHAP contributions are in log-odds, not percentage points. Categorical labels refer to encoded indicators, which may be present or absent. SHAP does not prove causation.')
    with st.expander('Detailed SHAP analysis and submitted customer'):
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.json(st.session_state.customer)


    st.divider()
    st.subheader('✦ AI Retention Insights')
    st.caption('Powered by Qwen2.5 1.5B via local Ollama')
    if st.button('Generate AI Retention Strategy', type='primary', key='generate_ai'):
        try:
            with st.spinner('Generating personalized recommendations...'):
                response = requests.post(f'{API_URL}/recommend', json={'prediction_id': result['prediction_id']}, timeout=210)
                response.raise_for_status()
                text = response.json()['ai_recommendations']
                if not isinstance(text, str) or not text.strip():
                    raise ValueError('Empty AI response')
                st.session_state.ai_recommendations = text
        except (requests.RequestException, ValueError, KeyError) as e:
            st.error(f'AI generation failed: {e}. Check that FastAPI and Ollama are running.')
    if st.session_state.get('ai_recommendations'):
        st.markdown(st.session_state.ai_recommendations)
        st.caption('AI-generated suggestions require business review before implementation.')


# Scroll only after a successful prediction, not on ordinary reruns.
if st.session_state.pop('scroll_to_results', False) and result is not None:
    revision = st.session_state.get('scroll_revision', 0)
    # The revision changes the iframe content for every new prediction.
    scroll_html = """
    <!-- prediction revision: __REVISION__ -->
    <script>
    (function () {
        const maxAttempts = 40;
        let attempts = 0;
        function scrollToResults() {
            try {
                const doc = window.parent.document;
                const target = doc.getElementById('prediction-results');
                const openDialog = [...doc.querySelectorAll('[role="dialog"]')]
                    .some(el => el.getClientRects().length > 0);
                if (target && !openDialog) {
                    // Allow Streamlit's layout and dialog focus to settle.
                    setTimeout(() => {
                        const heading = doc.getElementById('prediction-results');
                        if (heading) heading.scrollIntoView({behavior: 'smooth', block: 'start'});
                    }, 250);
                    return;
                }
                if (++attempts < maxAttempts) setTimeout(scrollToResults, 100);
            } catch (error) {
                // Some hosted browsers restrict access to the parent frame.
                console.warn('Automatic result scrolling unavailable:', error);
            }
        }
        setTimeout(scrollToResults, 100);
    })();
    </script>
    """.replace('__REVISION__', str(revision))
    components.html(scroll_html, height=0, scrolling=False)

st.divider()
with st.expander('About This Project', expanded=False):
    st.caption('Explore the data, methodology, measured results and technology behind the system.')
    overview, metrics, tools, features = st.tabs(['Overview','Model performance','Architecture & tools','19 features'])
    with overview:
        st.subheader('AI-Powered Customer Churn & Retention Intelligence System')
        st.write('A portfolio project that estimates telecom customer churn risk and explains individual predictions using SHAP. The IBM Telco Customer Churn sample dataset represents a fictional telecom provider, not a real customer database.')
        st.write('7,043 customers; 21 original columns; 19 input features. customerID is excluded and Churn is the target.')
        st.write('Historical churn labels describe customers who left. A precise future prediction horizon has not been validated.')
        st.write('Status: local prediction and explainability working. GenAI integration added; end-to-end verification and public deployment are pending.')
    with metrics:
        st.subheader('Recorded test results vs targets')
        st.table(pd.DataFrame({'Metric':['ROC-AUC','Churn recall','Top 30% churn capture'],'Actual':['0.8438','75.67%','65.51%'],'Target':['0.89','82%','78%']}))
        st.write('Test accuracy: 75.37%. Selected XGBoost threshold: 0.30. Logistic Regression, Random Forest and XGBoost were compared using validation data.')
        st.caption('Recorded project results; not recomputed by this dashboard. The test set was inspected during earlier development, so independent evaluation is still desirable.')
    with tools:
        st.code('MySQL → Pandas / scikit-learn → XGBoost + SHAP\n                 ↓ saved model (Joblib)\n              FastAPI / Uvicorn\n                 ↕ HTTP JSON\n              Streamlit / Plotly',language=None)
        st.table(pd.DataFrame([('Python','Application and ML programming'),('MySQL / SQLAlchemy','Historical data storage and access'),('Pandas / scikit-learn','Preprocessing and validation'),('XGBoost','Churn classification'),('SHAP','Prediction explanations'),('Joblib','Model persistence'),('FastAPI / Uvicorn','Prediction API and server'),('Requests','HTTP communication'),('Streamlit','Interactive frontend'),('Plotly','Interactive charts')],columns=['Tool','Purpose']))
    with features:
        st.table(pd.DataFrame([('Gender','Recorded gender'),('SeniorCitizen','Senior citizen indicator'),('Partner','Has a partner'),('Dependents','Has dependents'),('tenure','Months with provider'),('PhoneService','Telephone subscription'),('MultipleLines','Multiple telephone lines'),('InternetService','DSL, fiber optic or none'),('OnlineSecurity','Internet security add-on'),('OnlineBackup','Online backup add-on'),('DeviceProtection','Device protection add-on'),('TechSupport','Technical support add-on'),('StreamingTV','TV streaming service'),('StreamingMovies','Movie streaming service'),('Contract','Agreement duration'),('PaperlessBilling','Digital billing'),('PaymentMethod','Bill payment method'),('MonthlyCharges','Monthly billed amount'),('TotalCharges','Accumulated charges')],columns=['Feature','Meaning']))
st.caption('Gorijala Chandra Charan · Customer Churn Intelligence')
