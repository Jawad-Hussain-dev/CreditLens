from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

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
    return ExplanationEngine()

@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

meta = read_json(A / 'feature_metadata.json')
model = read_json(A / 'model_info.json')
info = read_json(A / 'explainer_info.json')

st.markdown('''<style>
.block-container {max-width: 1250px; padding-top: 2rem;}
[data-testid="stMetric"] {border: 1px solid #80808044; border-radius: 12px; padding: 15px;}
</style>''', unsafe_allow_html=True)
st.sidebar.title('🛡️ CreditLens')
page = st.sidebar.radio('Navigation', ['Overview','Risk Prediction','Model Performance','Research Findings','Methodology'])
st.sidebar.caption('Educational ML prototype • Taiwan credit card data (2005)')

def figure(name):
    path = F / name
    if path.exists(): st.image(str(path))

def chart(table, method):
    t = table.nlargest(10,'absolute_importance').sort_values('absolute_importance').copy()
    t['label'] = t['condition'] if method == 'LIME' else t['feature'].map(FEATURE_LABELS)
    t['direction'] = np.where(t.importance >= 0,'Positive','Negative')
    fig = px.bar(t,x='importance',y='label',orientation='h',color='direction',color_discrete_map={'Positive':'#dc5252','Negative':'#357bc4'},hover_data=['feature','value'],labels={'importance':'Local coefficient' if method=='LIME' else 'Probability contribution','label':''})
    fig.update_layout(height=420,showlegend=False,margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(fig,use_container_width=True)

if page == 'Overview':
    st.title('CreditLens | Explainable Credit Risk')
    st.write('Explore credit card default predictions and understand how the model arrives at them using LIME and SHAP.')
    cols = st.columns(4)
    for c,label,value in zip(cols,['Dataset observations','Financial features','Held-out observations','Selected model'],[f"{meta['dataset_rows']:,}",len(FEATURES),f"{meta['test_rows']:,}",model['model_name']]): c.metric(label,value)
    st.subheader('From financial profile to explanation')
    st.write('Validated inputs → Saved XGBoost model → Default probability → LIME and SHAP → Reliability diagnostics')
    st.subheader('Research highlights')
    s=read_json(R/'explanation_statistics.json')['evaluation_50']
    a,b,c=st.columns(3)
    a.metric('Mean LIME R²',f"{s['mean_lime_r2']:.3f}")
    b.metric('Mean top-3 agreement',f"{s['mean_top3_agreement']:.1%}")
    c.metric('SHAP checks passed',f"{s['shap_reconstruction_passes']}/{s['observations']}")
    st.warning('Low local fidelity is common in this experiment. Agreement between explanations does not guarantee fidelity.')
    figure('01_target_distribution.png')
    st.markdown('[UCI dataset source](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)')

elif page == 'Risk Prediction':
    st.title('Risk prediction and local explanations')
    st.caption('Enter one customer profile. All monetary amounts are in New Taiwan dollars (NT$).')
    stats=meta['feature_statistics']
    profiles={'Training medians':{f:float(stats[f]['median']) for f in FEATURES}}
    for label,name in [('Strong agreement','high_fidelity_agreement'),('Low fidelity','low_fidelity'),('Disagreement','explanation_disagreement')]:
        p=R/'case_studies'/f'{name}_observation.csv'
        if p.exists(): profiles[label]=read_csv(p).iloc[0][FEATURES].to_dict()
    selected=st.selectbox('Starting profile',list(profiles))
    if st.session_state.get('profile_name') != selected:
        for f,v in profiles[selected].items(): st.session_state['input_'+f]=int(v)
        st.session_state['profile_name']=selected
        st.session_state.pop('analysis',None)
    values={}
    with st.form('customer'):
        values['LIMIT_BAL']=st.number_input('Credit limit (NT$)',min_value=1,step=1000,key='input_LIMIT_BAL')
        st.caption('Repayment codes: -2 = no consumption; -1 = paid duly; 0 = revolving credit; positive values = months delayed (9 = nine or more).')
        for i,month in enumerate(MONTHS):
            st.markdown('**'+month+'**')
            c1,c2,c3=st.columns(3)
            pay=REPAYMENT_FEATURES[i]; bill=f'BILL_AMT{i+1}'; amt=f'PAY_AMT{i+1}'
            values[pay]=c1.number_input('Repayment status',min_value=-2,max_value=9,step=1,key='input_'+pay)
            values[bill]=c2.number_input('Bill amount (NT$)',step=100,key='input_'+bill)
            values[amt]=c3.number_input('Payment amount (NT$)',min_value=0,step=100,key='input_'+amt)
        submitted=st.form_submit_button('Analyze credit risk',type='primary')
    if submitted:
        st.session_state.pop('analysis',None)
        try:
            if not np.isfinite(list(values.values())).all(): raise ValueError('Inputs must be finite.')
            with st.spinner('Generating LIME and SHAP explanations...'):
                st.session_state['analysis']=(values.copy(),load_engine().explain(values))
        except Exception as exc: st.error(f'Analysis failed: {exc}')
    if 'analysis' in st.session_state:
        submitted_values,res=st.session_state['analysis']
        if submitted_values != values: st.info('Results below correspond to the last submitted profile. Submit again to update.')
        outside=[FEATURE_LABELS[f] for f,v in submitted_values.items() if v < stats[f]['min'] or v > stats[f]['max']]
        if outside: st.warning('Outside training range: '+', '.join(outside)+'. Interpret with caution.')
        p,l,s,g=(res[k] for k in ['prediction','lime','shap','agreement'])
        st.subheader('Prediction results')
        a,b,c=st.columns(3)
        a.metric('Default probability',f"{p['default_probability']:.2%}")
        b.metric('No-default probability',f"{p['no_default_probability']:.2%}")
        c.metric('Predicted class','Default' if p['prediction'] else 'No default')
        st.caption('Classification threshold: 0.50. Probabilities are model estimates, not guaranteed outcomes.')
        st.progress(float(p['default_probability']))
        left,right=st.columns(2)
        with left:
            st.subheader('LIME explanation'); chart(l['features'],'LIME')
            st.metric('Weighted local R²',f"{l['fidelity_r2']:.4f}")
            st.write(f"Black-box output: {l['black_box_prediction']:.6f} | Surrogate: {l['surrogate_prediction']:.6f}")
            st.write(f"Absolute error: {l['prediction_error']:.6f}")
            if l['fidelity_r2']<.5: st.warning('Low local fidelity: interpret LIME cautiously.')
            st.dataframe(l['features'],hide_index=True)
        with right:
            st.subheader('SHAP explanation'); chart(s['features'],'SHAP')
            st.metric('Reconstruction error',f"{s['reconstruction_error']:.2e}")
            st.write(f"Baseline: {s['baseline']:.6f} | Reconstructed: {s['reconstructed_output']:.6f}")
            st.write(f"Model output: {s['model_output']:.6f}")
            if s['reconstruction_error']<=1e-5: st.success('Additivity check passed.')
            else: st.warning('Additivity check failed.')
            st.dataframe(s['features'],hide_index=True)
        st.subheader('Explanation agreement')
        a,b=st.columns(2); a.metric('Top-3 overlap',f"{g['top3_agreement']:.2%}")
        d=g['directional_agreement']; b.metric('Directional agreement','N/A' if d is None else f'{d:.2%}')
        st.write('Shared features: '+(', '.join(g['shared_features']) or 'None'))
        st.caption('Signs are compared only for nonzero shared features; LIME conditions and SHAP background contributions have different reference meanings.')
        st.write(res['interpretation'])
        st.download_button('Download submitted profile',pd.DataFrame([submitted_values]).to_csv(index=False),'credit_profile.csv','text/csv')

elif page=='Model Performance':
    st.title('Model performance')
    t=read_csv(R/'model_comparison.csv')
    st.dataframe(t,hide_index=True)
    st.plotly_chart(px.bar(t,x='model',y=['cv_roc_auc','roc_auc'],barmode='group',labels={'value':'ROC-AUC','model':'Model'}),use_container_width=True)
    st.write('XGBoost was selected using training cross-validation ROC-AUC, before evaluating the held-out test set. Small differences between tree models should not be treated as statistically significant.')
    for name in ['09_roc_curves.png','10_precision_recall_curves.png','11_confusion_matrices.png','13_tuning_improvement.png','14_logistic_coefficients.png']: figure(name)
    st.subheader('Hyperparameter experiments'); st.dataframe(read_csv(R/'validation_results.csv'),hide_index=True)

elif page=='Research Findings':
    st.title('Explanation reliability experiments')
    n=st.radio('Evaluation sample',[50,30],horizontal=True)
    s=read_json(R/'explanation_statistics.json')[f'evaluation_{n}']
    a,b,c=st.columns(3); a.metric('Mean LIME R²',f"{s['mean_lime_r2']:.4f}"); b.metric('Top-3 overlap',f"{s['mean_top3_agreement']:.2%}"); c.metric('SHAP passes',f"{s['shap_reconstruction_passes']}/{n}")
    st.dataframe(read_csv(R/f'explanation_summary_{n}.csv'))
    st.dataframe(read_csv(R/f'explanation_evaluation_{n}.csv'),hide_index=True)
    st.caption('Figures below use the full 50-observation sample.')
    for name in ['15_lime_fidelity_distribution.png','16_lime_prediction_error.png','17_lime_prediction_comparison.png','18_shap_reconstruction_error.png','19_top3_agreement.png','20_directional_agreement.png','21_fidelity_vs_agreement.png']: figure(name)
    st.subheader('Representative cases (50-observation sample)')
    cases=read_csv(R/'case_studies'/'selected_cases.csv'); st.dataframe(cases,hide_index=True)
    for name in ['high_fidelity_agreement','low_fidelity','explanation_disagreement']:
        st.write(name.replace('_',' ').title())
        if name=='high_fidelity_agreement': st.caption('Relatively high fidelity; no sampled case reached R² = 0.7.')
        for method in ['lime','shap']:
            p=R/'case_studies'/f'{name}_{method}.png'
            if p.exists(): st.image(str(p))
    st.subheader('Five-seed stability'); st.dataframe(read_csv(R/'lime_seed_stability.csv'),hide_index=True)
    figure('22_lime_seed_fidelity.png'); figure('23_lime_seed_feature_heatmap.png')
    st.info('Stable feature rankings do not establish high local fidelity. Stability was evaluated for one observation only.')

else:
    st.title('Methodology and limitations')
    st.write('The UCI credit card default dataset contains 30,000 observations from Taiwan in 2005. Four demographic variables were excluded; 19 financial features remain. Identical financial profiles were grouped during splitting and cross-validation to reduce leakage.')
    st.write('Logistic Regression is the interpretable baseline. Random Forest, XGBoost and LightGBM are the black-box alternatives. Hyperparameters were selected using five-fold stratified grouped cross-validation and ROC-AUC.')
    st.write('LIME fits a weighted local linear surrogate on 5,000 perturbations. Permutation SHAP approximates feature contributions to default probability using 100 training background observations and a budget of 1,000 evaluations. SHAP additivity is not proof of causal or attribution accuracy.')
    st.write('The 50-observation evaluation includes a nested 30-observation subset to address both assignment sample-size instructions. R² below 0.5 is a project-specific warning threshold, not a universal standard.')
    st.write('Limitations include historical dataset shift, class imbalance, low default recall at the chosen threshold, potentially unrealistic perturbations, correlated features and untested fairness. Excluding demographics does not eliminate proxy bias.')
    st.json(info)
    st.warning('Educational prototype only. Do not use for real credit approval, denial or lending decisions.')
