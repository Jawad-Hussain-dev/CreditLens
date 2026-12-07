from pathlib import Path
import sys
import json
import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from threading import RLock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from config import FEATURES, FEATURE_LABELS, MONTHS, REPAYMENT_FEATURES
from explainability import ExplanationEngine

st.set_page_config(page_title='CreditLens', page_icon='🛡️', layout='wide')
A = ROOT / 'artifacts'
R = ROOT / 'results'
F = R / 'figures'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@st.cache_resource
def load_engine():
    return ExplanationEngine(), RLock()


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


meta = read_json(A / 'feature_metadata.json')
model = read_json(A / 'model_info.json')
info = read_json(A / 'explainer_info.json')

st.sidebar.markdown("### ◈ CREDITLENS")
st.sidebar.caption("EXPLAINABLE RISK INTELLIGENCE")
light = st.sidebar.toggle("Light appearance", value=False)
BG, PANEL, FG, MUTED, EDGE = ("#f1f5fa", "#ffffff", "#14243a", "#52647c", "#d9e3ef") if light else ("#091321", "#111f32", "#e8f1ff", "#a3b6d0", "#263b55")
st.markdown(f"""<style>
.stApp {{background:{BG}; color:{FG};}}
[data-testid="stHeader"] {{background:{BG};}}
.block-container {{max-width:1440px;padding:2.5rem 3rem 4rem;}}
[data-testid="stSidebar"] {{background:{PANEL};border-right:1px solid {EDGE};}}
[data-testid="stSidebar"] * {{color:{FG};}}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {{color:{FG};}}
[data-testid="stCaptionContainer"] p {{color:{MUTED};}}
[data-testid="stMetric"] {{background:{PANEL};border:1px solid {EDGE};border-radius:16px;padding:20px;min-height:110px;box-shadow:0 8px 24px #0000000c;}}
[data-testid="stMetricValue"] {{color:{FG};font-weight:700;}}
[data-testid="stForm"] {{background:{PANEL};border:1px solid {EDGE};border-radius:18px;padding:24px;}}
[data-baseweb="input"], [data-baseweb="select"] > div {{background:{PANEL};color:{FG};border-color:{EDGE};}}
[data-baseweb="input"] input {{color:{FG};}}
.stButton button,.stFormSubmitButton button {{border-radius:10px;font-weight:650;}}
.stFormSubmitButton button, [data-testid="stFormSubmitButton"] button, [data-testid="stForm"] button[kind="primaryFormSubmit"] {{background:#2563eb !important;color:#ffffff !important;border:0 !important;min-height:48px;width:100%;}}
[data-testid="stDownloadButton"] button {{background:{PANEL} !important;color:{FG} !important;border:1px solid {EDGE} !important;border-radius:10px;}}
[data-testid="stDownloadButton"] button p {{color:{FG} !important;}}
[data-testid="stExpander"] {{background:{PANEL};border:1px solid {EDGE};border-radius:14px;}}
[data-testid="stExpander"] summary {{color:{FG};font-weight:600;}}
.hero {{background:linear-gradient(120deg,#102849,#163d75);border:1px solid #315d91;border-radius:22px;padding:32px;margin-bottom:24px;color:#fff;}}
.hero h1 {{color:#fff;margin:8px 0;font-size:2.4rem;line-height:1.15;}}
.hero p {{color:#d2e5ff;margin:0;max-width:760px;}}
.eyebrow {{font-size:11px;font-weight:700;letter-spacing:2px;color:#8ec5ff;}}
@media(max-width:700px) {{.block-container {{padding:1.2rem;}} .hero {{padding:20px;}} .hero h1 {{font-size:1.7rem;}}}}
</style>""", unsafe_allow_html=True)
page = st.sidebar.radio('WORKSPACE', ['Overview', 'Risk Prediction', 'Model Performance', 'Research Findings', 'Methodology'])
st.sidebar.divider()
st.sidebar.caption('MODEL / XGBoost · 19 features')
st.sidebar.caption('EXPLAINERS / LIME + Permutation SHAP')
st.sidebar.caption('Educational research prototype · Taiwan, 2005')
st.sidebar.markdown('[Source repository](https://github.com/Jawad-Hussain-dev/CreditLens) · [Live app](https://creditlens-xai.streamlit.app/)')


def hero(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def render_plot(fig):
    fig.update_layout(template='plotly_white' if light else 'plotly_dark', paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=FG), margin=dict(l=20, r=20, t=35, b=20))
    st.plotly_chart(fig, width='stretch', theme=None)


def gauge(probability):
    fig = go.Figure(go.Indicator(mode='gauge+number', value=probability * 100, number={'suffix': '%', 'valueformat': '.2f'}, title={'text': 'Estimated default probability'}, gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#438bff'}, 'bgcolor': PANEL, 'steps': [{'range': [0, 50], 'color': '#385471'}, {'range': [50, 100], 'color': '#704553'}], 'threshold': {'line': {'color': '#e9a64a', 'width': 3}, 'value': 50, 'thickness': 0.8}}))
    fig.update_layout(height=280)
    render_plot(fig)


def figure(name):
    path = F / name
    if path.exists():
        st.image(str(path))


def scroll_to(anchor):
    js = ("<script>try{const el=window.parent.document.getElementById('" + anchor + "');"
          "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}}catch(e){}</script>")
    components.html(js, height=0, scrolling=False)


def fmt_money(value):
    return f"{value:,.0f}"


def format_lime_condition(condition):
    text = str(condition).strip()
    try:
        single = re.match(r'^([A-Za-z_0-9]+)\s*(<=|>=|<|>|=)\s*(-?\d+(?:\.\d+)?)$', text)
        if single:
            feature, op, value = single.group(1), single.group(2), float(single.group(3))
            label = FEATURE_LABELS.get(feature, feature)
            symbol = {'<=': '≤', '>=': '≥', '<': '<', '>': '>', '=': '='}[op]
            if feature.startswith(('BILL_AMT', 'PAY_AMT', 'LIMIT_BAL')):
                return f"{label} {symbol} NT${fmt_money(value)}"
            return f"{label} {symbol} {value:g}"
        ranged = re.match(r'^(-?\d+(?:\.\d+)?)\s*<\s*([A-Za-z_0-9]+)\s*<=\s*(-?\d+(?:\.\d+)?)$', text)
        if ranged:
            low, feature, high = float(ranged.group(1)), ranged.group(2), float(ranged.group(3))
            label = FEATURE_LABELS.get(feature, feature)
            if feature.startswith(('BILL_AMT', 'PAY_AMT', 'LIMIT_BAL')):
                return f"{label} NT${fmt_money(low)}–{fmt_money(high)}"
            return f"{label} {low:g}–{high:g}"
    except Exception:
        pass
    return text


def chart(table, method):
    t = table.nlargest(10, 'absolute_importance').sort_values('absolute_importance').copy()
    if method == 'LIME':
        t['label'] = t['condition'].map(format_lime_condition)
    else:
        t['label'] = t['feature'].map(FEATURE_LABELS)
    t['direction'] = np.where(t.importance >= 0, 'Positive', 'Negative')
    fig = px.bar(t, x='importance', y='label', orientation='h', color='direction', color_discrete_map={'Positive': '#dc5252', 'Negative': '#357bc4'}, hover_data=['feature', 'value'], labels={'importance': 'Local coefficient' if method == 'LIME' else 'Probability contribution', 'label': ''})
    fig.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    render_plot(fig)
    st.caption("Red bars increase the estimated default risk; blue bars reduce it.")


if page == 'Overview':
    hero('01 / INTELLIGENCE OVERVIEW', 'Credit risk, made explainable.', 'Explore model predictions, understand their drivers and examine the reliability of local explanations. This is an educational prototype, not a lending decision tool.')
    cols = st.columns(4)
    for c, label, value in zip(cols, ['Dataset observations', 'Financial features', 'Held-out observations', 'Selected model'], [f"{meta['dataset_rows']:,}", len(FEATURES), f"{meta['test_rows']:,}", model['model_name']]):
        c.metric(label, value)
    comparison = read_csv(R / 'model_comparison.csv')
    selected_row = comparison.loc[comparison['model'] == model['model_name']].iloc[0]
    a, b, c = st.columns(3)
    a.metric('Held-out ROC-AUC', f"{selected_row['roc_auc']:.4f}")
    b.metric('Held-out accuracy', f"{selected_row['accuracy']:.2%}")
    c.metric('Default recall', f"{selected_row['recall']:.2%}")
    st.caption('Default recall of 35.88% means the model misses about 64% of actual defaults at the 0.50 threshold.')
    ordered = comparison.sort_values('roc_auc')
    bench = px.bar(ordered, x='roc_auc', y='model', orientation='h', color_discrete_sequence=['#438bff'], labels={'roc_auc': 'Held-out ROC-AUC', 'model': ''}, title='Model benchmark', text=ordered['roc_auc'].map(lambda v: f"{v:.4f}"))
    bench.update_xaxes(range=[0.70, 0.80])
    bench.update_traces(textposition='outside')
    render_plot(bench)
    st.caption('The axis starts at 0.70 so the small differences between models are visible.')
    st.subheader('From financial profile to explanation')
    st.write('Validated inputs → Saved XGBoost model → Default probability → LIME and SHAP → Reliability diagnostics')
    st.subheader('Research highlights')
    s = read_json(R / 'explanation_statistics.json')['evaluation_50']
    a, b, c = st.columns(3)
    a.metric('Mean LIME R²', f"{s['mean_lime_r2']:.3f}")
    b.metric('Mean top-3 agreement', f"{s['mean_top3_agreement']:.1%}")
    c.metric('SHAP checks passed', f"{s['shap_reconstruction_passes']}/{s['observations']}")
    st.warning('Low local fidelity is common in this experiment. Agreement between explanations does not guarantee fidelity.')
    figure('01_target_distribution.png')
    st.markdown('[UCI dataset source](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)')

elif page == 'Risk Prediction':
    hero('02 / RISK WORKSPACE', 'Analyze a financial profile', 'Submit one observation to the saved model and explore the evidence behind its prediction.')
    st.caption('Enter one customer profile. All monetary amounts are in New Taiwan dollars (NT$).')
    stats = meta['feature_statistics']
    profiles = {'Training medians': {f: float(stats[f]['median']) for f in FEATURES}}
    for label, name in [('Strong agreement', 'high_fidelity_agreement'), ('Low fidelity', 'low_fidelity'), ('Disagreement', 'explanation_disagreement')]:
        p = R / 'case_studies' / f'{name}_observation.csv'
        if p.exists():
            profiles[label] = read_csv(p).iloc[0][FEATURES].to_dict()
    selected = st.selectbox('Starting profile', list(profiles))

    def apply_profile(values):
        for f in FEATURES:
            st.session_state['input_' + f] = int(values[f])

    if st.session_state.get('profile_name') != selected:
        apply_profile(profiles[selected])
        st.session_state['profile_name'] = selected
        st.session_state.pop('analysis', None)
        st.session_state.pop('last_form_values', None)
    else:
        fallback = st.session_state.get('last_form_values') or profiles[selected]
        for f in FEATURES:
            if ('input_' + f) not in st.session_state:
                st.session_state['input_' + f] = int(fallback[f])

    if 'analysis' in st.session_state:
        _, previous = st.session_state['analysis']
        pp, pl, ps, pg = (previous[k] for k in ['prediction', 'lime', 'shap', 'agreement'])
        st.markdown('<div id="cl-summary"></div>', unsafe_allow_html=True)
        st.subheader('Latest result')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Default probability', f"{pp['default_probability']:.2%}")
        m2.metric('Predicted class', 'Default' if pp['prediction'] else 'No default')
        m3.metric('LIME local R²', f"{pl['fidelity_r2']:.3f}")
        m4.metric('Top-3 agreement', f"{pg['top3_agreement']:.0%}")
        if pl['fidelity_r2'] < 0.5:
            st.warning('LIME fidelity is low for this profile. Treat the LIME panel cautiously.')
        else:
            st.success('LIME fidelity is acceptable for this profile.')

    values = {}
    with st.form('customer'):
        values['LIMIT_BAL'] = st.number_input('Credit limit (NT$)', min_value=1, step=1000, key='input_LIMIT_BAL', help=f"Typical: NT${stats['LIMIT_BAL']['median']:,.0f} (range {stats['LIMIT_BAL']['min']:,.0f}–{stats['LIMIT_BAL']['max']:,.0f})")
        st.caption('Repayment codes: −2 = no consumption; −1 = paid duly; 0 = revolving credit; positive values = months delayed (9 = nine or more).')
        for i, month in enumerate(MONTHS):
            with st.expander(month, expanded=(i == 0)):
                c1, c2, c3 = st.columns(3)
                pay = REPAYMENT_FEATURES[i]
                bill = f'BILL_AMT{i + 1}'
                amt = f'PAY_AMT{i + 1}'
                values[pay] = c1.number_input('Repayment status', min_value=-2, max_value=9, step=1, key='input_' + pay, help='−2 no consumption · −1 paid duly · 0 revolving credit · 1+ months delayed')
                values[bill] = c2.number_input('Bill amount (NT$)', step=100, key='input_' + bill, help=f"Typical: NT${stats[bill]['median']:,.0f} (range {stats[bill]['min']:,.0f}–{stats[bill]['max']:,.0f})")
                values[amt] = c3.number_input('Payment amount (NT$)', min_value=0, step=100, key='input_' + amt, help=f"Typical: NT${stats[amt]['median']:,.0f} (range 0–{stats[amt]['max']:,.0f})")
        submitted = st.form_submit_button('Analyze credit risk', type='primary')

    if submitted:
        st.session_state.pop('analysis', None)
        try:
            if not np.isfinite(list(values.values())).all():
                raise ValueError('Inputs must be finite.')
            with st.spinner('Generating LIME and SHAP explanations...'):
                engine, lock = load_engine()
                with lock:
                    st.session_state['analysis'] = (values.copy(), engine.explain(values))
            st.session_state['last_form_values'] = dict(values)
            st.session_state['scroll_to_results'] = True
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
        else:
            st.rerun()

    if 'analysis' in st.session_state:
        submitted_values, res = st.session_state['analysis']
        st.markdown('<div id="cl-results"></div>', unsafe_allow_html=True)
        if st.session_state.pop('scroll_to_results', False):
            scroll_to('cl-summary')
        if submitted_values != values:
            st.info('Results below correspond to the last submitted profile. Submit again to update.')
        outside = [FEATURE_LABELS.get(f, f) for f, v in submitted_values.items() if v < stats[f]['min'] or v > stats[f]['max']]
        if outside:
            st.warning('Outside training range: ' + ', '.join(outside) + '. Interpret with caution.')
        p, l, s, g = (res[k] for k in ['prediction', 'lime', 'shap', 'agreement'])
        st.subheader('Prediction results')
        a, b, c = st.columns(3)
        a.metric('Default probability', f"{p['default_probability']:.2%}")
        b.metric('No-default probability', f"{p['no_default_probability']:.2%}")
        c.metric('Predicted class', 'Default' if p['prediction'] else 'No default')
        st.caption('Classification threshold: 0.50. Probabilities are model estimates, not guaranteed outcomes.')
        gauge(float(p['default_probability']))
        st.caption('The amber marker indicates the classification threshold, not a lending recommendation.')
        left, right = st.columns(2)
        with left:
            st.subheader('LIME explanation')
            chart(l['features'], 'LIME')
            st.metric('Weighted local R²', f"{l['fidelity_r2']:.4f}")
            st.write(f"Black-box output: {l['black_box_prediction']:.6f} | Surrogate: {l['surrogate_prediction']:.6f}")
            st.write(f"Absolute error: {l['prediction_error']:.6f}")
            if l['fidelity_r2'] < .5:
                st.warning('Low local fidelity: interpret LIME cautiously.')
            st.dataframe(l['features'].drop(columns=['absolute_importance']), hide_index=True, width='stretch')
        with right:
            st.subheader('SHAP explanation')
            chart(s['features'], 'SHAP')
            st.metric('Reconstruction error', f"{s['reconstruction_error']:.2e}")
            st.write(f"Baseline: {s['baseline']:.6f} | Reconstructed: {s['reconstructed_output']:.6f}")
            st.write(f"Model output: {s['model_output']:.6f}")
            st.caption('SHAP values are on the probability scale (0–1), not log-odds.')
            if s['reconstruction_error'] <= 1e-5:
                st.success('Additivity check passed.')
            else:
                st.warning('Additivity check failed.')
            st.dataframe(s['features'].drop(columns=['absolute_importance']), hide_index=True, width='stretch')
        st.subheader('Explanation agreement')
        a, b = st.columns(2)
        a.metric('Top-3 overlap', f"{g['top3_agreement']:.2%}")
        d = g['directional_agreement']
        b.metric('Directional agreement', 'N/A' if d is None else f'{d:.2%}')
        shared_labels = ', '.join(FEATURE_LABELS.get(f, f) for f in g['shared_features']) or 'None'
        st.write('Shared features: ' + shared_labels)
        st.caption(f"Directional matches: {g['direction_matches']} / {g['comparable_features']} comparable features")
        st.caption('Signs are compared only for nonzero shared features; LIME conditions and SHAP background contributions have different reference meanings.')
        st.info(res['interpretation'])
        report = {'profile': submitted_values, 'prediction': p, 'lime': {k: v for k, v in l.items() if k != 'features'}, 'shap': {k: v for k, v in s.items() if k != 'features'}, 'agreement': g, 'interpretation': res['interpretation']}
        report['lime']['features'] = l['features'].to_dict(orient='records')
        report['shap']['features'] = s['features'].to_dict(orient='records')
        st.download_button('Download analysis report (JSON)', json.dumps(report, indent=2, default=str), 'creditlens_analysis.json', 'application/json')
        st.download_button('Download submitted profile', pd.DataFrame([submitted_values]).to_csv(index=False), 'credit_profile.csv', 'text/csv')

elif page == 'Model Performance':
    hero('03 / MODEL LAB', 'Performance intelligence', 'Compare four trained models using grouped cross-validation and held-out evaluation.')
    t = read_csv(R / 'model_comparison.csv')
    st.dataframe(t, hide_index=True)
    render_plot(px.bar(t, x='model', y=['cv_roc_auc', 'roc_auc'], barmode='group', color_discrete_sequence=['#438bff', '#28b9b1'], labels={'value': 'ROC-AUC', 'model': 'Model'}))
    st.write('XGBoost was selected using training cross-validation ROC-AUC, before evaluating the held-out test set. Small differences between tree models should not be treated as statistically significant.')
    for name in ['09_roc_curves.png', '10_precision_recall_curves.png', '11_confusion_matrices.png', '13_tuning_improvement.png', '14_logistic_coefficients.png']:
        figure(name)
    st.subheader('Hyperparameter experiments')
    st.dataframe(read_csv(R / 'validation_results.csv'), hide_index=True)

elif page == 'Research Findings':
    hero('04 / RESEARCH LAB', 'Explanation reliability', 'Explore fidelity, feature agreement, reconstruction and stability across held-out observations.')
    n = st.radio('Evaluation sample', [50, 30], horizontal=True)
    s = read_json(R / 'explanation_statistics.json')[f'evaluation_{n}']
    a, b, c = st.columns(3)
    a.metric('Mean LIME R²', f"{s['mean_lime_r2']:.4f}")
    b.metric('Top-3 overlap', f"{s['mean_top3_agreement']:.2%}")
    c.metric('SHAP passes', f"{s['shap_reconstruction_passes']}/{n}")
    st.dataframe(read_csv(R / f'explanation_summary_{n}.csv'), hide_index=True)
    with st.expander(f'Raw per-observation evaluation ({n} rows)'):
        st.dataframe(read_csv(R / f'explanation_evaluation_{n}.csv'), hide_index=True)
    if n == 30:
        st.caption('Figures and case studies below always use the full 50-observation sample; the 30-observation nested subset is used for the summary statistics above.')
    else:
        st.caption('Figures and case studies below use the full 50-observation sample.')
    tabs = st.tabs(['LIME fidelity', 'SHAP additivity', 'Agreement'])
    with tabs[0]:
        for name in ['15_lime_fidelity_distribution.png', '16_lime_prediction_error.png', '17_lime_prediction_comparison.png']:
            figure(name)
    with tabs[1]:
        figure('18_shap_reconstruction_error.png')
    with tabs[2]:
        for name in ['19_top3_agreement.png', '20_directional_agreement.png', '21_fidelity_vs_agreement.png']:
            figure(name)
    st.subheader('Representative cases (50-observation sample)')
    cases = read_csv(R / 'case_studies' / 'selected_cases.csv')
    st.dataframe(cases, hide_index=True)
    for name in ['high_fidelity_agreement', 'low_fidelity', 'explanation_disagreement']:
        st.write(name.replace('_', ' ').title())
        if name == 'high_fidelity_agreement':
            st.caption('Relatively high fidelity; no sampled case reached R² = 0.7.')
        for col, method in zip(st.columns(2), ['lime', 'shap']):
            p = R / 'case_studies' / f'{name}_{method}.png'
            if p.exists():
                col.image(str(p), caption=method.upper())
    st.subheader('Five-seed stability')
    st.dataframe(read_csv(R / 'lime_seed_stability.csv'), hide_index=True)
    figure('22_lime_seed_fidelity.png')
    figure('23_lime_seed_feature_heatmap.png')
    st.info('Stable feature rankings do not establish high local fidelity. Stability was evaluated for one observation only.')

else:
    hero('05 / RESEARCH DOCUMENTATION', 'Methodology & limitations', 'Understand the experimental design, assumptions and responsible-use boundaries.')
    st.write('The UCI credit card default dataset contains 30,000 observations from Taiwan in 2005. Four demographic variables were excluded; 19 financial features remain. Identical financial profiles were grouped during splitting and cross-validation to reduce leakage.')
    st.write('Logistic Regression is the interpretable baseline. Random Forest, XGBoost and LightGBM are the black-box alternatives. Hyperparameters were selected using five-fold stratified grouped cross-validation and ROC-AUC.')
    st.write('LIME fits a weighted local linear surrogate on 5,000 perturbations. Permutation SHAP approximates feature contributions to default probability using 100 training background observations and a budget of 1,000 evaluations. SHAP additivity is not proof of causal or attribution accuracy.')
    st.write('The 50-observation evaluation includes a nested 30-observation subset to address both assignment sample-size instructions. R² below 0.5 is a project-specific warning threshold, not a universal standard.')
    st.write('Limitations include historical dataset shift, class imbalance, low default recall at the chosen threshold, potentially unrealistic perturbations, correlated features and untested fairness. Excluding demographics does not eliminate proxy bias.')
    with st.expander('Technical details: explainer configuration'):
        st.json(info)
    st.warning('Educational prototype only. Do not use for real credit approval, denial or lending decisions.')
