import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import os

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VG Sales Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* Dark arcade background */
.stApp {
    background: #0d0d14;
    color: #e8e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #13131f !important;
    border-right: 1px solid #2a2a40;
}
[data-testid="stSidebar"] * {
    color: #e8e8f0 !important;
}

/* Header banner */
.hero-banner {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border: 1px solid #e94560;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 60% 40%, rgba(233,69,96,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.hero-title span {
    color: #e94560;
}
.hero-sub {
    color: #a0a0c0;
    font-size: 1rem;
    margin: 0;
    font-family: 'JetBrains Mono', monospace;
}

/* Metric cards */
.metric-card {
    background: #13131f;
    border: 1px solid #2a2a40;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #e94560;
    font-family: 'JetBrains Mono', monospace;
    margin: 0;
}
.metric-label {
    font-size: 0.78rem;
    color: #7070a0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 0.25rem 0 0 0;
}

/* Result box */
.result-box {
    background: linear-gradient(135deg, #13131f, #1a1a2e);
    border: 2px solid #e94560;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-title {
    font-size: 0.85rem;
    color: #a0a0c0;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.5rem;
}
.result-value {
    font-size: 3.5rem;
    font-weight: 700;
    color: #e94560;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1;
}
.result-unit {
    font-size: 1rem;
    color: #7070a0;
    margin-top: 0.3rem;
}

/* Tier badge */
.tier-badge {
    display: inline-block;
    padding: 0.35rem 1rem;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 0.75rem;
}
.tier-aaa   { background: #1a3a1a; color: #4ade80; border: 1px solid #4ade80; }
.tier-aa    { background: #1a2e3a; color: #60a5fa; border: 1px solid #60a5fa; }
.tier-a     { background: #2a2a1a; color: #facc15; border: 1px solid #facc15; }
.tier-indie { background: #2a1a1a; color: #f87171; border: 1px solid #f87171; }

/* Section headers */
.section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #e94560;
    font-weight: 600;
    margin-bottom: 0.5rem;
    display: block;
}

/* Input styling override */
[data-testid="stSelectbox"] > div,
[data-testid="stNumberInput"] > div {
    background: #1a1a2e !important;
}

/* Info box */
.info-row {
    background: #13131f;
    border-left: 3px solid #e94560;
    border-radius: 0 8px 8px 0;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.9rem;
    color: #c0c0d8;
}
.info-row strong { color: #e8e8f0; }

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Constants ────────────────────────────────────────────────────────────────
PLATFORMS = ['2600', '3DO', '3DS', 'DC', 'DS', 'GB', 'GBA', 'GC', 'GEN', 'GG',
             'N64', 'NES', 'NG', 'PC', 'PCFX', 'PS', 'PS2', 'PS3', 'PS4', 'PSP',
             'PSV', 'SAT', 'SCD', 'SNES', 'TG16', 'WS', 'Wii', 'WiiU', 'X360', 'XB', 'XOne']

GENRES = ['Action', 'Adventure', 'Fighting', 'Misc', 'Platform', 'Puzzle',
          'Racing', 'Role-Playing', 'Shooter', 'Simulation', 'Sports', 'Strategy']

TOP_PUBLISHERS = ['Electronic Arts', 'Activision', 'Namco Bandai Games', 'Ubisoft',
                  'Konami Digital Entertainment', 'THQ', 'Nintendo',
                  'Sony Computer Entertainment', 'Sega', 'Take-Two Interactive',
                  'Capcom', 'Atari', 'Tecmo Koei', 'Square Enix',
                  'Warner Bros. Interactive Entertainment', 'Disney Interactive Studios',
                  'Eidos Interactive', 'Midway Games', '505 Games', 'Other']

PLATFORM_DISPLAY = {
    'PS2': 'PlayStation 2', 'PS3': 'PlayStation 3', 'PS4': 'PlayStation 4',
    'PS': 'PlayStation 1', 'PSP': 'PlayStation Portable', 'PSV': 'PS Vita',
    'X360': 'Xbox 360', 'XOne': 'Xbox One', 'XB': 'Xbox',
    'Wii': 'Nintendo Wii', 'WiiU': 'Wii U', 'NES': 'NES', 'SNES': 'SNES',
    'N64': 'Nintendo 64', 'GC': 'GameCube', 'DS': 'Nintendo DS',
    '3DS': 'Nintendo 3DS', 'GB': 'Game Boy', 'GBA': 'Game Boy Advance',
    'PC': 'PC', '2600': 'Atari 2600', 'DC': 'Dreamcast', 'SAT': 'Sega Saturn',
    'GEN': 'Sega Genesis', 'GG': 'Game Gear', 'SCD': 'Sega CD',
    '3DO': '3DO', 'NG': 'Neo Geo', 'PCFX': 'PC-FX', 'TG16': 'TurboGrafx-16', 'WS': 'WonderSwan'
}

# ─── Model Training (runs once, cached) ───────────────────────────────────────
@st.cache_resource
def load_or_train_model():
    """Train model from dataset or load pkl if available."""

    # Try loading saved pkl first
    if os.path.exists('trained_model.pkl') and os.path.exists('scaler.pkl'):
        try:
            model  = pickle.load(open('trained_model.pkl', 'rb'))
            scaler = joblib.load('scaler.pkl')
            le_p   = joblib.load('le_platform.pkl')
            le_g   = joblib.load('le_genre.pkl')
            # Load top features list
            top_features = joblib.load('top_features.pkl') if os.path.exists('top_features.pkl') else None
            if top_features:
                return model, scaler, le_p, le_g, top_features
        except Exception:
            pass

    # Otherwise retrain from CSV
    csv_path = 'vgsales.csv'
    if not os.path.exists(csv_path):
        return None, None, None, None, None

    df = pd.read_csv(csv_path)

    # --- Cleaning ---
    df['Year'].fillna(df['Year'].median(), inplace=True)
    df['Publisher'].fillna(df['Publisher'].mode()[0], inplace=True)
    df.drop_duplicates(inplace=True)

    # Outlier cap on target
    Q1, Q3 = df['Global_Sales'].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df['Global_Sales'] = df['Global_Sales'].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

    # --- Feature engineering ---
    le_p = LabelEncoder().fit(df['Platform'])
    le_g = LabelEncoder().fit(df['Genre'])
    df['Platform_enc'] = le_p.transform(df['Platform'])
    df['Genre_enc']    = le_g.transform(df['Genre'])

    top_pub = df['Publisher'].value_counts().head(19).index
    df['Publisher_grouped'] = df['Publisher'].apply(lambda x: x if x in top_pub else 'Other')
    df = pd.get_dummies(df, columns=['Publisher_grouped'], drop_first=True)

    df['Year'] = df['Year'].astype(int)
    df['Era']  = pd.cut(df['Year'], bins=[1979,1989,1999,2009,2020],
                        labels=['80s','90s','2000s','2010s'])
    df = pd.get_dummies(df, columns=['Era'], drop_first=True)
    df['Log_Global_Sales'] = np.log1p(df['Global_Sales'])

    drop_cols = ['Rank','Name','Platform','Genre','Publisher','Global_Sales','Log_Global_Sales']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    y = df['Log_Global_Sales']

    # Convert bool cols
    bool_cols = X.select_dtypes(include='bool').columns
    X[bool_cols] = X[bool_cols].astype(int)

    # Scale
    scale_cols = ['Year','NA_Sales','EU_Sales','JP_Sales','Other_Sales']
    scaler = StandardScaler()
    X[scale_cols] = scaler.fit_transform(X[scale_cols])

    # Feature selection – top 20 by mutual info
    from sklearn.feature_selection import mutual_info_regression
    mi = mutual_info_regression(X, y, random_state=42)
    mi_df = pd.DataFrame({'Feature': X.columns, 'MI': mi}).sort_values('MI', ascending=False)
    top_features = mi_df['Feature'].head(20).tolist()
    X_sel = X[top_features]

    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    # Save for next run
    pickle.dump(model,  open('trained_model.pkl','wb'))
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(le_p,   'le_platform.pkl')
    joblib.dump(le_g,   'le_genre.pkl')
    joblib.dump(top_features, 'top_features.pkl')

    return model, scaler, le_p, le_g, top_features


def build_input_vector(platform, genre, publisher, year, na, eu, jp, other,
                       scaler, le_p, le_g, top_features):
    """Build the feature vector matching training pipeline."""
    row = {}

    # Encodings
    try:
        row['Platform_enc'] = le_p.transform([platform])[0]
    except Exception:
        row['Platform_enc'] = 0
    try:
        row['Genre_enc'] = le_g.transform([genre])[0]
    except Exception:
        row['Genre_enc'] = 0

    # Publisher OHE – match training column names
    top_pub_list = TOP_PUBLISHERS[:-1]  # exclude 'Other' (drop_first handles it)
    pub_grouped = publisher if publisher in top_pub_list else 'Other'
    for p in top_pub_list[1:]:   # drop_first removes first publisher alphabetically
        col = f'Publisher_grouped_{p}'
        row[col] = 1 if pub_grouped == p else 0

    # Year
    row['Year'] = year

    # Regional sales (raw – will be scaled)
    row['NA_Sales']    = na
    row['EU_Sales']    = eu
    row['JP_Sales']    = jp
    row['Other_Sales'] = other

    # Era OHE
    if   year <= 1989: era = '80s'
    elif year <= 1999: era = '90s'
    elif year <= 2009: era = '2000s'
    else:              era = '2010s'

    for e in ['90s', '2000s', '2010s']:   # drop_first removes '80s'
        row[f'Era_{e}'] = 1 if era == e else 0

    df_row = pd.DataFrame([row])

    # Scale numerical columns
    scale_cols = ['Year','NA_Sales','EU_Sales','JP_Sales','Other_Sales']
    sc_cols_present = [c for c in scale_cols if c in df_row.columns]
    df_row[sc_cols_present] = scaler.transform(df_row[sc_cols_present])

    # Align to top_features
    for col in top_features:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[top_features]

    return df_row


def get_tier(sales):
    if sales >= 5:    return ("AAA Blockbuster 🏆", "tier-aaa")
    elif sales >= 2:  return ("Major Release 💎",   "tier-aa")
    elif sales >= 0.5:return ("Mid-Tier Title ⭐",  "tier-a")
    else:             return ("Indie / Niche 🎯",   "tier-indie")


# ─── Load Model ───────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model, scaler, le_p, le_g, top_features = load_or_train_model()

model_ready = model is not None

# ─── Hero Banner ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <p class="hero-title">🎮 VG Sales <span>Predictor</span></p>
    <p class="hero-sub">Random Forest · 16,000+ games · Global Sales Forecast</p>
</div>
""", unsafe_allow_html=True)

if not model_ready:
    st.error("⚠️ `vgsales.csv` not found. Place it in the same folder as `app.py` and restart.")
    st.stop()

# ─── Layout ───────────────────────────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<span class="section-label">Game Details</span>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        platform_display = st.selectbox(
            "Platform",
            options=[PLATFORM_DISPLAY.get(p, p) for p in PLATFORMS],
            index=PLATFORMS.index('PS2')
        )
        platform = PLATFORMS[[PLATFORM_DISPLAY.get(p, p) for p in PLATFORMS].index(platform_display)]

    with col2:
        genre = st.selectbox("Genre", options=GENRES, index=GENRES.index('Action'))

    publisher = st.selectbox("Publisher", options=TOP_PUBLISHERS, index=TOP_PUBLISHERS.index('Electronic Arts'))

    year = st.slider("Release Year", min_value=1980, max_value=2020, value=2010, step=1)

    st.markdown('<span class="section-label" style="margin-top:1rem;display:block;">Regional Sales (millions of units)</span>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        na_sales    = st.number_input("🇺🇸 North America", min_value=0.0, max_value=50.0, value=1.5, step=0.1, format="%.2f")
        jp_sales    = st.number_input("🇯🇵 Japan",         min_value=0.0, max_value=20.0, value=0.3, step=0.1, format="%.2f")
    with c2:
        eu_sales    = st.number_input("🇪🇺 Europe",        min_value=0.0, max_value=30.0, value=0.8, step=0.1, format="%.2f")
        other_sales = st.number_input("🌍 Other Regions", min_value=0.0, max_value=15.0, value=0.2, step=0.1, format="%.2f")

    predict_btn = st.button("🎯 Predict Global Sales", use_container_width=True, type="primary")

with right:
    st.markdown('<span class="section-label">Prediction Result</span>', unsafe_allow_html=True)

    if predict_btn:
        with st.spinner("Running model..."):
            X_input = build_input_vector(
                platform, genre, publisher, year,
                na_sales, eu_sales, jp_sales, other_sales,
                scaler, le_p, le_g, top_features
            )
            log_pred  = model.predict(X_input)[0]
            pred_sales = np.expm1(log_pred)

        tier_label, tier_class = get_tier(pred_sales)

        st.markdown(f"""
        <div class="result-box">
            <p class="result-title">Predicted Global Sales</p>
            <p class="result-value">{pred_sales:.2f}</p>
            <p class="result-unit">million units worldwide</p>
            <span class="tier-badge {tier_class}">{tier_label}</span>
        </div>
        """, unsafe_allow_html=True)

        # Breakdown cards
        st.markdown("<br>", unsafe_allow_html=True)
        total_regional = na_sales + eu_sales + jp_sales + other_sales

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""<div class="metric-card">
                <p class="metric-value">{total_regional:.2f}M</p>
                <p class="metric-label">Regional Total</p></div>""", unsafe_allow_html=True)
        with m2:
            uplift = pred_sales - total_regional
            sign = "+" if uplift >= 0 else ""
            st.markdown(f"""<div class="metric-card">
                <p class="metric-value">{sign}{uplift:.2f}M</p>
                <p class="metric-label">Model Uplift</p></div>""", unsafe_allow_html=True)
        with m3:
            pct = (na_sales / pred_sales * 100) if pred_sales > 0 else 0
            st.markdown(f"""<div class="metric-card">
                <p class="metric-value">{pct:.0f}%</p>
                <p class="metric-label">NA Share</p></div>""", unsafe_allow_html=True)

        # Input summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="section-label">Input Summary</span>', unsafe_allow_html=True)
        for label, val in [
            ("Platform", platform_display), ("Genre", genre),
            ("Publisher", publisher), ("Year", year),
            ("NA Sales", f"{na_sales}M"), ("EU Sales", f"{eu_sales}M"),
            ("JP Sales", f"{jp_sales}M"), ("Other", f"{other_sales}M")
        ]:
            st.markdown(f'<div class="info-row"><strong>{label}:</strong> {val}</div>', unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="background:#13131f; border:1px dashed #2a2a40; border-radius:12px;
                    padding:3rem 2rem; text-align:center; color:#4a4a6a; margin-top:1rem;">
            <p style="font-size:2.5rem; margin:0">🎮</p>
            <p style="margin:0.5rem 0 0 0; font-size:0.95rem;">
                Fill in the game details and hit<br><strong style="color:#e94560;">Predict Global Sales</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📊 About the Model")
    st.markdown("""
    **Algorithm:** Random Forest Regressor  
    **Tuned via:** RandomizedSearchCV  
    **Target:** Log-transformed `Global_Sales`  
    **Training data:** 16,598 games (1980–2020)
    """)

    st.divider()
    st.markdown("### 🏆 Sales Tiers")
    st.markdown("""
    🟢 **AAA Blockbuster** — 5M+ units  
    🔵 **Major Release** — 2–5M units  
    🟡 **Mid-Tier Title** — 0.5–2M units  
    🔴 **Indie / Niche** — < 0.5M units  
    """)

    st.divider()
    st.markdown("### 💡 Tips")
    st.markdown("""
    - NA Sales is the **strongest predictor**
    - Action & Sports genres drive higher sales
    - PS2 / Wii era games peaked in volume
    - Multi-region coverage boosts global totals
    """)

    st.divider()
    st.caption("ML Capstone Project · Innomatics Research Labs")
