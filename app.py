import streamlit as st
import pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go, time
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ── Config ──────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="🚗 MPG Predictor", page_icon="🚗", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Poppins',sans-serif}
.stApp{background:linear-gradient(135deg,#0f0c29,#302b63,#24243e)}
.hero{background:linear-gradient(135deg,#667eea,#764ba2);border-radius:20px;padding:2.5rem 2rem;margin-bottom:2rem;text-align:center;box-shadow:0 20px 60px rgba(102,126,234,.3);animation:slideD .8s ease-out;position:relative;overflow:hidden}
.hero::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;background:radial-gradient(circle,rgba(255,255,255,.1) 0%,transparent 60%);animation:rot 10s linear infinite}
.hero h1{color:#fff;font-size:2.5rem;font-weight:800;margin:0;text-shadow:2px 2px 4px rgba(0,0,0,.2);position:relative;z-index:1}
.hero p{color:rgba(255,255,255,.9);font-size:1.1rem;margin-top:.5rem;position:relative;z-index:1}
@keyframes slideD{from{opacity:0;transform:translateY(-30px)}to{opacity:1;transform:translateY(0)}}
@keyframes slideU{from{opacity:0;transform:translateY(30px)}to{opacity:1;transform:translateY(0)}}
@keyframes fadeS{from{opacity:0;transform:scale(.9)}to{opacity:1;transform:scale(1)}}
@keyframes pulse{0%,100%{box-shadow:0 0 20px rgba(102,126,234,.4)}50%{box-shadow:0 0 40px rgba(102,126,234,.8)}}
@keyframes rot{0%{transform:rotate(0)}100%{transform:rotate(360deg)}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
@keyframes shimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}
.mc{background:linear-gradient(135deg,rgba(102,126,234,.2),rgba(118,75,162,.2));border:1px solid rgba(102,126,234,.3);border-radius:16px;padding:1.5rem;text-align:center;animation:slideU .6s ease-out;transition:.3s}
.mc:hover{transform:translateY(-5px) scale(1.02);box-shadow:0 12px 40px rgba(102,126,234,.3)}
.mv{font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#667eea,#764ba2);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.ml{color:rgba(255,255,255,.7);font-size:.85rem;font-weight:500;text-transform:uppercase;letter-spacing:1px;margin-top:.3rem}
.rp{background:linear-gradient(135deg,#00b09b,#96c93d);border-radius:20px;padding:2rem;text-align:center;color:#fff;animation:fadeS .5s ease-out,pulse 2s infinite;box-shadow:0 15px 50px rgba(0,176,155,.4)}
.rn{background:linear-gradient(135deg,#eb3349,#f45c43);border-radius:20px;padding:2rem;text-align:center;color:#fff;animation:fadeS .5s ease-out,pulse 2s infinite;box-shadow:0 15px 50px rgba(235,51,73,.4)}
.ri{font-size:3.5rem;animation:float 3s ease-in-out infinite}
.rt{font-size:1.4rem;font-weight:700;margin-top:.5rem}
.rs{font-size:.95rem;opacity:.9;margin-top:.3rem}
.gc{background:rgba(255,255,255,.05);backdrop-filter:blur(20px);border:1px solid rgba(255,255,255,.1);border-radius:20px;padding:2rem;margin-bottom:1.5rem;animation:fadeS .6s ease-out;transition:.3s}
.gc:hover{border-color:rgba(102,126,234,.5);box-shadow:0 8px 32px rgba(102,126,234,.2);transform:translateY(-2px)}
.sh{display:flex;align-items:center;gap:.75rem;margin:1.5rem 0 1rem}
.sh .ic{width:42px;height:42px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:1.3rem;background:linear-gradient(135deg,#667eea,#764ba2);box-shadow:0 4px 15px rgba(102,126,234,.3)}
.sh .tx{color:#fff;font-size:1.3rem;font-weight:700}
.gb{position:relative;border-radius:20px;padding:2px;background:linear-gradient(135deg,#667eea,#764ba2,#667eea);background-size:200% 200%;animation:shimmer 3s linear infinite}
.gbi{background:#1a1a2e;border-radius:18px;padding:1.5rem}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#1a1a2e,#16213e);border-right:1px solid rgba(102,126,234,.2)}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{background:rgba(255,255,255,.05);border-radius:10px;color:rgba(255,255,255,.7);padding:10px 20px;border:1px solid rgba(255,255,255,.1)}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#667eea,#764ba2)!important;color:#fff!important}
.stProgress>div>div>div>div{background:linear-gradient(90deg,#667eea,#764ba2)}
.stButton>button{background:linear-gradient(135deg,#667eea,#764ba2);color:#fff;border:none;border-radius:12px;padding:.7rem 2.5rem;font-weight:600;font-size:1rem;transition:.3s;box-shadow:0 4px 15px rgba(102,126,234,.4)}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 25px rgba(102,126,234,.6)}
#MainMenu{visibility:hidden}footer{visibility:hidden}
.fh{color:#667eea;font-size:1.1rem;font-weight:600;margin-bottom:.5rem;display:flex;align-items:center;gap:.5rem}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

def metric_card(val, label):
    return f'<div class="mc"><div class="mv">{val}</div><div class="ml">{label}</div></div>'

def section_header(icon, text):
    return f'<div class="sh"><div class="ic">{icon}</div><div class="tx">{text}</div></div>'

def dark_plotly(fig, h=350):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='white'), height=h,
                      xaxis=dict(gridcolor='rgba(255,255,255,.05)'),
                      yaxis=dict(gridcolor='rgba(255,255,255,.05)'))
    return fig

# ── Data & Models ───────────────────────────────────────────────────────────────
FEATURES = ['cylinders','displacement','horsepower','weight','acceleration','model year','origin']

@st.cache_data
def load_data():
    import os
    path = os.path.join(os.path.dirname(__file__), "auto-mpg.csv")
    df = pd.read_csv(path, na_values='?')
    df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
    return df

@st.cache_resource
def train_models(df):
    X, y = df[FEATURES].copy(), (df['mpg'] > df['mpg'].median()).astype(int)
    mask = X.notna().all(axis=1); X, y = X[mask], y[mask]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
    sc = StandardScaler(); Xtr_s, Xte_s = sc.fit_transform(Xtr), sc.transform(Xte)
    lr = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr_s, ytr)
    knn = KNeighborsClassifier(n_neighbors=19).fit(Xtr_s, ytr)
    lr_p, knn_p = lr.predict(Xte_s), knn.predict(Xte_s)
    return dict(lr=lr, knn=knn, sc=sc,
                lr_acc=accuracy_score(yte,lr_p), knn_acc=accuracy_score(yte,knn_p),
                lr_cm=confusion_matrix(yte,lr_p), knn_cm=confusion_matrix(yte,knn_p),
                lr_rep=classification_report(yte,lr_p,output_dict=True),
                knn_rep=classification_report(yte,knn_p,output_dict=True),
                coefs=lr.coef_[0], feats=FEATURES)

df = load_data()
M = train_models(df)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="text-align:center;padding:1rem 0"><div style="font-size:3rem;animation:float 3s ease-in-out infinite">🚗</div>'
                '<h2 style="color:#fff;font-weight:700;margin:.5rem 0 0">MPG Predictor</h2>'
                '<p style="color:rgba(255,255,255,.6);font-size:.85rem">AI-Powered Fuel Efficiency</p></div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigate", ["🏠 Predict","📊 Data Explorer","🤖 Models","ℹ️ About"], label_visibility="collapsed")
    st.markdown('---<div style="text-align:center"><p style="color:rgba(255,255,255,.4);font-size:.75rem">Built with ❤️ Streamlit</p></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Predict":
    st.markdown('<div class="hero"><h1>🚗 MPG Mileage Impact Predictor</h1><p>Predict whether a vehicle has positive or negative mileage impact using ML</p></div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    for c, v, l in [(c1,str(len(df)),"📦 Total Records"),(c2,f"{M['lr_acc']*100:.1f}%","📈 LR Accuracy"),
                     (c3,f"{M['knn_acc']*100:.1f}%","🎯 KNN Accuracy"),(c4,"7","🔧 Features")]:
        c.markdown(metric_card(v,l), unsafe_allow_html=True)

    st.markdown(section_header("🔮","Predict Mileage Impact"), unsafe_allow_html=True)
    st.markdown('<div class="gc">', unsafe_allow_html=True)
    cl,cm,cr = st.columns(3)
    with cl:
        st.markdown('<div class="fh">⚙️ Engine Specs</div>', unsafe_allow_html=True)
        cyl = st.select_slider("Cylinders", [3,4,5,6,8], 4)
        disp = st.slider("Displacement (cu in)", 60.0, 460.0, 150.0, 5.0)
        hp = st.slider("Horsepower", 40.0, 230.0, 100.0, 5.0)
    with cm:
        st.markdown('<div class="fh">⚖️ Physical Specs</div>', unsafe_allow_html=True)
        wt = st.slider("Weight (lbs)", 1600, 5200, 3000, 50)
        acc = st.slider("Acceleration (0-60 sec)", 8.0, 25.0, 15.0, 0.5)
    with cr:
        st.markdown('<div class="fh">🌍 Origin & Year</div>', unsafe_allow_html=True)
        yr = st.slider("Model Year", 70, 82, 76)
        org = st.selectbox("Origin", [1,2,3], format_func=lambda x:{1:"🇺🇸 USA",2:"🇪🇺 Europe",3:"🇯🇵 Japan"}[x])
    st.markdown('</div>', unsafe_allow_html=True)

    mc1, mc2 = st.columns([2,1])
    with mc1: sel = st.radio("Choose Model", ["Logistic Regression","KNN (k=19)"], horizontal=True)
    with mc2: btn = st.button("🔮 Predict Now", width="stretch", type="primary")

    if btn:
        bar = st.progress(0)
        for i in range(100): time.sleep(.006); bar.progress(i+1)
        bar.empty()

        inp = M['sc'].transform(pd.DataFrame([[cyl,disp,hp,wt,acc,yr,org]], columns=FEATURES))
        mdl = M['lr'] if "Logistic" in sel else M['knn']
        pred, proba = mdl.predict(inp), mdl.predict_proba(inp)[0]

        _,rc,_ = st.columns([1,2,1])
        with rc:
            if pred[0]==1:
                st.markdown('<div class="rp"><div class="ri">🌿</div><div class="rt">Positive Mileage Impact!</div><div class="rs">Lower CO₂ emissions 🌍</div></div>', unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown('<div class="rn"><div class="ri">⛽</div><div class="rt">Negative Mileage Impact</div><div class="rs">Higher fuel consumption & CO₂</div></div>', unsafe_allow_html=True)
                st.snow()

        st.markdown("<br>", unsafe_allow_html=True)
        gc1,gc2 = st.columns(2)
        with gc1:
            fg = go.Figure(go.Indicator(mode="gauge+number", value=max(proba)*100,
                title={'text':"Confidence",'font':{'color':'white','size':18}},
                number={'suffix':'%','font':{'color':'white','size':36}},
                gauge={'axis':{'range':[50,100],'tickcolor':'white'},'bar':{'color':'#667eea'},'bgcolor':'rgba(255,255,255,.1)',
                       'steps':[{'range':[50,70],'color':'rgba(235,51,73,.3)'},{'range':[70,85],'color':'rgba(255,193,7,.3)'},{'range':[85,100],'color':'rgba(0,176,155,.3)'}]}))
            st.plotly_chart(dark_plotly(fg, 300), width="stretch")
        with gc2:
            fb = go.Figure(go.Bar(x=['Negative','Positive'], y=[proba[0]*100,proba[1]*100],
                marker=dict(color=['#eb3349','#00b09b']), text=[f'{proba[0]*100:.1f}%',f'{proba[1]*100:.1f}%'],
                textposition='auto', textfont=dict(color='white',size=16)))
            fb.update_layout(title=dict(text="Class Probabilities",font=dict(color='white',size=18)),
                             yaxis=dict(range=[0,100],title='%'))
            st.plotly_chart(dark_plotly(fb,300), width="stretch")

        st.markdown(section_header("📋","Input Summary"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({'Feature':['🔧 Cylinders','📐 Displacement','🏎️ Horsepower','⚖️ Weight','🚀 Acceleration','📅 Model Year','🌍 Origin'],
            'Value':[str(cyl),f"{disp} cu in",f"{hp} HP",f"{wt} lbs",f"{acc} sec",f"19{yr}",{1:"🇺🇸 USA",2:"🇪🇺 Europe",3:"🇯🇵 Japan"}[org]]}),
            width="stretch", hide_index=True)

# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<div class="hero"><h1>📊 Data Explorer</h1><p>Interactive visualizations of the Auto-MPG dataset</p></div>', unsafe_allow_html=True)
    st.markdown(section_header("📦","Dataset Overview"), unsafe_allow_html=True)
    for c, v, l in zip(st.columns(4), [df.shape[0],df.shape[1],df.isnull().sum().sum(),f"{df['mpg'].median():.1f}"],
                       ["Rows","Columns","Missing","Median MPG"]):
        c.markdown(metric_card(v,l), unsafe_allow_html=True)
    with st.expander("📋 Preview Raw Data"): st.dataframe(df.head(20), width="stretch")

    t1,t2,t3,t4 = st.tabs(["📈 Distributions","🔗 Correlations","🌐 3D Scatter","📊 Comparisons"])
    with t1:
        col = st.selectbox("Feature", ['mpg']+FEATURES)
        st.plotly_chart(dark_plotly(px.histogram(df,x=col,nbins=30,color_discrete_sequence=['#667eea'],
            title=f"Distribution of {col.title()}",marginal="box",template="plotly_dark"),400), width="stretch")
        st.plotly_chart(dark_plotly(px.violin(df,x='origin',y='mpg',color='origin',
            color_discrete_map={1:'#eb3349',2:'#667eea',3:'#00b09b'},title="MPG by Origin",
            template="plotly_dark",box=True,points="all"),400), width="stretch")
    with t2:
        nc = df.select_dtypes(include=[np.number]).columns.tolist()
        st.plotly_chart(dark_plotly(px.imshow(df[nc].corr(),text_auto='.2f',color_continuous_scale='RdBu_r',
            title="Correlation Heatmap",template="plotly_dark",aspect="auto"),550), width="stretch")
    with t3:
        st.plotly_chart(dark_plotly(px.scatter_3d(df.dropna(),x='horsepower',y='weight',z='mpg',color='mpg',
            color_continuous_scale='Viridis',title="HP × Weight × MPG",template="plotly_dark",opacity=.8),600), width="stretch")
    with t4:
        a,b = st.columns(2)
        with a: st.plotly_chart(dark_plotly(px.box(df,x='cylinders',y='mpg',color='cylinders',
            title="MPG by Cylinders",template="plotly_dark",color_discrete_sequence=px.colors.qualitative.Set2),380), width="stretch")
        with b:
            avg = df.groupby('model year')['mpg'].mean().reset_index()
            fig = px.line(avg,x='model year',y='mpg',title="Avg MPG Over Years",template="plotly_dark",markers=True)
            fig.update_traces(line=dict(color='#667eea',width=3),marker=dict(size=8,color='#764ba2'),fill='tozeroy',fillcolor='rgba(102,126,234,.1)')
            st.plotly_chart(dark_plotly(fig,380), width="stretch")
        st.plotly_chart(dark_plotly(px.scatter(df.dropna(),x='weight',y='mpg',color='origin',size='horsepower',
            title="Weight vs MPG",template="plotly_dark",color_discrete_map={1:'#eb3349',2:'#667eea',3:'#00b09b'},
            hover_data=['cylinders','acceleration','model year']),420), width="stretch")

# ════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Models":
    st.markdown('<div class="hero"><h1>🤖 Model Performance</h1><p>Compare Logistic Regression and KNN results</p></div>', unsafe_allow_html=True)
    st.markdown(section_header("🏆","Accuracy"), unsafe_allow_html=True)
    a1,a2 = st.columns(2)
    for c, name, acc_val in [(a1,"📈 Logistic Regression",M['lr_acc']),(a2,"🎯 K-Nearest Neighbors",M['knn_acc'])]:
        c.markdown(f'<div class="gb"><div class="gbi" style="text-align:center"><div style="font-size:1.5rem;margin-bottom:.5rem">{name}</div>'
                   f'<div class="mv" style="font-size:3rem">{acc_val*100:.2f}%</div><div class="ml" style="margin-top:.5rem">Test Accuracy</div></div></div>', unsafe_allow_html=True)

    fig = go.Figure(go.Bar(x=['Logistic Regression','KNN (k=19)'],y=[M['lr_acc']*100,M['knn_acc']*100],
        marker=dict(color=['#667eea','#764ba2']),text=[f"{M['lr_acc']*100:.2f}%",f"{M['knn_acc']*100:.2f}%"],
        textposition='outside',textfont=dict(color='white',size=16)))
    fig.update_layout(title=dict(text="Accuracy Comparison",font=dict(color='white',size=20)),yaxis=dict(range=[0,105],title='%'))
    st.plotly_chart(dark_plotly(fig,400), width="stretch")

    st.markdown(section_header("🔢","Confusion Matrices"), unsafe_allow_html=True)
    labs = ['Negative Impact','Positive Impact']
    cm1,cm2 = st.columns(2)
    for c, cm, title in [(cm1,M['lr_cm'],"Logistic Regression"),(cm2,M['knn_cm'],"KNN")]:
        f = px.imshow(cm,x=labs,y=labs,text_auto=True,color_continuous_scale='Purples',title=title,template="plotly_dark")
        f.update_layout(xaxis_title="Predicted",yaxis_title="Actual")
        c.plotly_chart(dark_plotly(f,400), width="stretch")

    st.markdown(section_header("📝","Classification Reports"), unsafe_allow_html=True)
    rt1,rt2 = st.tabs(["📈 Logistic Regression","🎯 KNN"])
    cats = ['Precision','Recall','F1-Score']
    for tab, rep, name in [(rt1,M['lr_rep'],"LR"),(rt2,M['knn_rep'],"KNN")]:
        with tab:
            st.dataframe(pd.DataFrame(rep).T.round(3), width="stretch")
            fr = go.Figure()
            for cls in ['0','1']:
                fr.add_trace(go.Scatterpolar(r=[rep[cls]['precision'],rep[cls]['recall'],rep[cls]['f1-score']],
                    theta=cats,fill='toself',name='Negative' if cls=='0' else 'Positive',opacity=.7))
            fr.update_layout(polar=dict(bgcolor='rgba(0,0,0,0)',radialaxis=dict(visible=True,range=[0,1],gridcolor='rgba(255,255,255,.1)')),
                             title=f"Per-Class Metrics ({name})")
            st.plotly_chart(dark_plotly(fr,400), width="stretch")

    st.markdown(section_header("📊","Feature Importance"), unsafe_allow_html=True)
    fi = pd.DataFrame({'Feature':M['feats'],'Coefficient':M['coefs']}).sort_values('Coefficient')
    st.plotly_chart(dark_plotly(px.bar(fi,x='Coefficient',y='Feature',orientation='h',title="LR Coefficients",
        template="plotly_dark",color='Coefficient',color_continuous_scale='RdBu',color_continuous_midpoint=0),400), width="stretch")

# ════════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown('<div class="hero"><h1>ℹ️ About This Project</h1><p>Understanding the MPG Mileage Impact Predictor</p></div>', unsafe_allow_html=True)
    a1,a2 = st.columns([2,1])
    with a1:
        st.markdown('<div class="gc"><h3 style="color:#667eea;margin-top:0">🎯 Project Overview</h3>'
            '<p style="color:rgba(255,255,255,.8);line-height:1.8">This app uses <strong>Machine Learning</strong> to predict whether a vehicle has a '
            '<strong style="color:#00b09b">positive</strong> or <strong style="color:#eb3349">negative</strong> mileage impact. '
            'Vehicles with above-median MPG are classified as positive impact (lower CO₂).</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="gc"><h3 style="color:#667eea;margin-top:0">📊 Dataset</h3>'
            '<p style="color:rgba(255,255,255,.8);line-height:1.8">The <strong>Auto-MPG</strong> dataset from UCI ML Repository — fuel efficiency data for cars from the 1970s-80s.</p>'
            '<ul style="color:rgba(255,255,255,.7);line-height:2"><li>⚙️ Cylinders</li><li>📐 Displacement</li><li>🏎️ Horsepower</li>'
            '<li>⚖️ Weight</li><li>🚀 Acceleration</li><li>📅 Model Year</li><li>🌍 Origin</li></ul></div>', unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="gc"><h3 style="color:#667eea;margin-top:0">🤖 Models</h3><div style="margin-top:1rem">'
            '<div style="background:rgba(102,126,234,.1);border-radius:12px;padding:1rem;margin-bottom:1rem;border-left:4px solid #667eea">'
            '<p style="color:#fff;font-weight:600;margin:0">📈 Logistic Regression</p><p style="color:rgba(255,255,255,.6);font-size:.85rem;margin:.3rem 0 0">Linear binary classifier — fast & interpretable.</p></div>'
            '<div style="background:rgba(118,75,162,.1);border-radius:12px;padding:1rem;border-left:4px solid #764ba2">'
            '<p style="color:#fff;font-weight:600;margin:0">🎯 KNN (k=19)</p><p style="color:rgba(255,255,255,.6);font-size:.85rem;margin:.3rem 0 0">Instance-based non-parametric classifier.</p></div></div></div>', unsafe_allow_html=True)
        tags = ['🐍 Python','🎈 Streamlit','🧠 Scikit-learn','📊 Plotly','🐼 Pandas','🔢 NumPy']
        st.markdown('<div class="gc"><h3 style="color:#667eea;margin-top:0">🛠️ Tech Stack</h3><div style="display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1rem">' +
            ''.join(f'<span style="background:rgba(102,126,234,.2);color:#667eea;padding:.4rem .8rem;border-radius:20px;font-size:.85rem;font-weight:500">{t}</span>' for t in tags) +
            '</div></div>', unsafe_allow_html=True)

    st.markdown(section_header("🔄","ML Pipeline"), unsafe_allow_html=True)
    steps = [("📥","Data Loading","Auto-MPG CSV"),("🧹","Preprocessing","Clean + Scale"),("✂️","Split","80/20"),("🤖","Training","LR & KNN"),("🔮","Predict","Classify")]
    for i,(c,(ic,ti,de)) in enumerate(zip(st.columns(5),steps)):
        c.markdown(f'<div class="mc" style="animation-delay:{i*.15}s"><div style="font-size:2rem;animation:float 3s ease-in-out infinite;animation-delay:{i*.3}s">{ic}</div>'
                   f'<div style="color:#fff;font-weight:600;margin-top:.5rem;font-size:.9rem">{ti}</div>'
                   f'<div style="color:rgba(255,255,255,.5);font-size:.75rem;margin-top:.3rem">{de}</div></div>', unsafe_allow_html=True)
