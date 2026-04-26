# ================================================================
#  AGRA SMART TOURISM SYSTEM  —  Streamlit Dashboard
#  Run command:  streamlit run streamlit_app.py
#  Files needed in same folder:
#    agra_final_dataset.csv
#    hotel_price_model.pkl
#    hotel_price_scaler.pkl
#    crowd_model.pkl
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.neighbors import NearestNeighbors

# ── PAGE CONFIG ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Agra Smart Tourism System",
    page_icon="🕌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
.main-header{
    background:linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
    padding:2rem 2.5rem;border-radius:16px;margin-bottom:1.5rem;text-align:center;
}
.main-header h1{color:#e2b96f;font-size:2.2rem;font-weight:700;margin:0 0 .4rem;}
.main-header p{color:#a0b4c8;font-size:1rem;margin:0;}
.sec-hdr{font-size:1.25rem;font-weight:600;color:#1a1a2e;
         border-left:5px solid #e2b96f;padding-left:12px;margin:1.5rem 0 1rem;}
.result-box{background:linear-gradient(135deg,#0f3460,#16213e);
            border-radius:14px;padding:1.5rem 2rem;text-align:center;margin:1rem 0;}
.result-price{font-size:3rem;font-weight:800;color:#e2b96f;line-height:1;}
.result-label{font-size:.9rem;color:#a0b4c8;margin-top:6px;}
.result-badge{display:inline-block;padding:5px 16px;border-radius:20px;
              font-size:.85rem;font-weight:600;margin-top:10px;}
.badge-budget{background:#d4edda;color:#155724;}
.badge-mid{background:#fff3cd;color:#856404;}
.badge-luxury{background:#f8d7da;color:#721c24;}
.rec-card{background:white;border:1px solid #e8e8e8;border-radius:12px;
          padding:1rem 1.2rem;margin:8px 0;border-left:4px solid #e2b96f;
          box-shadow:0 2px 6px rgba(0,0,0,.05);}
.rec-card h4{margin:0 0 6px;color:#0f3460;font-size:1rem;}
.rec-card p{margin:0;color:#555;font-size:.85rem;line-height:1.7;}
.sim-badge{background:#0f3460;color:white;padding:2px 10px;border-radius:10px;
           font-size:.75rem;font-weight:600;float:right;}
.crowd-high{background:#f8d7da;color:#721c24;padding:6px 18px;border-radius:20px;font-weight:600;}
.crowd-medium{background:#fff3cd;color:#856404;padding:6px 18px;border-radius:20px;font-weight:600;}
.crowd-low{background:#d4edda;color:#155724;padding:6px 18px;border-radius:20px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ================================================================
#  LOAD DATA & MODELS
# ================================================================

@st.cache_data
def load_data():
    df = pd.read_csv("agra_final_dataset.csv")
    df["Is_Peak_Season"] = df["Month"].apply(
        lambda m: 1 if m in [10,11,12,1,2,3] else 0)
    df["Crowd_Score"]         = df["CrowdLevel"].map({"Low":0,"Medium":1,"High":2})
    df["CrowdLevel_enc"]      = df["CrowdLevel"].map({"High":0,"Low":1,"Medium":2})
    df["Season_enc"]          = df["Season"].map({"Monsoon":0,"Summer":1,"Winter":2})
    df["Budget_Category_enc"] = df["Budget_Category"].map({"High":0,"Low":1,"Medium":2})
    le = LabelEncoder()
    df["Type_enc"] = le.fit_transform(df["Type"])
    return df

@st.cache_resource
def load_models():
    with open("hotel_price_model.pkl",  "rb") as f: pm = pickle.load(f)
    with open("hotel_price_scaler.pkl", "rb") as f: ps = pickle.load(f)
    with open("crowd_model.pkl",        "rb") as f: cm = pickle.load(f)
    return pm, ps, cm

@st.cache_data
def build_profile(_df):
    pt = _df.groupby("Place")["Type"].agg(
        lambda x: x.value_counts().index[0]).reset_index()
    pr = _df.groupby("Place").agg(
        Avg_Rating      =("Rating","mean"),
        Avg_Visitors    =("Visitors","mean"),
        Avg_EntryFee    =("EntryFee","mean"),
        Avg_Hotel_Price =("Hotel_Price_INR","mean"),
        Avg_Distance    =("Distance_From_Taj_km","mean"),
        Nearby_Places   =("Nearby_Places","first"),
    ).reset_index()
    pr = pr.merge(pt, on="Place")
    le2 = LabelEncoder()
    pr["Type_enc"] = le2.fit_transform(pr["Type"])
    mms = MinMaxScaler()
    feats = ["Avg_Rating","Avg_Visitors","Avg_EntryFee",
             "Avg_Hotel_Price","Avg_Distance","Type_enc"]
    X = mms.fit_transform(pr[feats])
    knn = NearestNeighbors(n_neighbors=6, metric="cosine")
    knn.fit(X)
    return pr, X, knn

df = load_data()
price_model, price_scaler, crowd_model = load_models()
profile, X_rec, knn = build_profile(df)

ALL_PLACES = sorted(df["Place"].unique().tolist())
ALL_TYPES  = sorted(df["Type"].unique().tolist())
MONTHS     = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
              7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}

CROWD_COLORS = {"Low":"#06D6A0","Medium":"#FFD166","High":"#FF6B6B"}

# ================================================================
#  SIDEBAR
# ================================================================

st.sidebar.markdown("## 🕌 Navigation")
st.sidebar.markdown("---")
page = st.sidebar.radio("Go to", [
    "🏠  Home & Overview",
    "💰  Hotel Price Predictor",
    "📍  Place Recommender",
    "👥  Crowd Forecast",
    "📊  Data Explorer",
    "📈  Model Performance",
], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Quick Stats")
st.sidebar.metric("Total places",  len(df["Place"].unique()))
st.sidebar.metric("Total records", f"{len(df):,}")
st.sidebar.metric("Avg rating",    f"{df['Rating'].mean():.2f}")
st.sidebar.metric("Avg hotel price", f"₹{df['Hotel_Price_INR'].mean():.0f}")
st.sidebar.markdown("---")
st.sidebar.caption("Data: India Tourism Statistics 2023 · Ministry of Tourism, GoI")

# ================================================================
#  PAGE: HOME
# ================================================================
if page == "🏠  Home & Overview":

    # Header Image (Tourist Spot - Taj Mahal)
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/d/da/Taj-Mahal.jpg",
        use_container_width=True
    )

    st.markdown("""
    <div class="main-header">
        <h1>Agra Smart Tourism System</h1>
        <p>Hotel Price Prediction &nbsp;·&nbsp; Place Recommendations &nbsp;·&nbsp; Crowd Forecast &nbsp;·&nbsp; Data Explorer</p>
    </div>""", unsafe_allow_html=True)

    # KPIs
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("📍 Places",       len(df["Place"].unique()))
    k2.metric("🗂️ Records",      f"{len(df):,}")
    k3.metric("⭐ Avg Rating",    f"{df['Rating'].mean():.2f}")
    k4.metric("🏨 Avg Hotel",     f"₹{df['Hotel_Price_INR'].mean():.0f}")
    k5.metric("👥 Avg Visitors",  f"{df['Visitors'].mean():,.0f}")

    st.markdown("---")
    st.markdown('<div class="sec-hdr">Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Agra Tourism — Exploratory Data Analysis",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.patch.set_facecolor("#f9f9f9")

    # 1 visitors by place
    avg_vis = df.groupby("Place")["Visitors"].mean().sort_values()
    axes[0,0].barh(avg_vis.index, avg_vis.values, color="#2E86AB", edgecolor="white")
    axes[0,0].set_title("Avg Monthly Visitors by Place", fontweight="bold")
    axes[0,0].set_xlabel("Avg Visitors / Month")
    axes[0,0].set_facecolor("#f9f9f9")

    # 2 hotel price by season
    sp = df.groupby("Season")["Hotel_Price_INR"].mean().reindex(["Winter","Monsoon","Summer"])
    bars = axes[0,1].bar(sp.index, sp.values,
                          color=["#FF6B6B","#06D6A0","#FFD166"],
                          edgecolor="white", width=0.5)
    for b, v in zip(bars, sp.values):
        axes[0,1].text(b.get_x()+b.get_width()/2, b.get_height()+20,
                        f"₹{v:.0f}", ha="center", fontsize=10, fontweight="bold")
    axes[0,1].set_title("Avg Hotel Price by Season", fontweight="bold")
    axes[0,1].set_ylabel("Price (₹)")
    axes[0,1].set_facecolor("#f9f9f9")

    # 3 monthly trend
    mv = df.groupby("Month")["Visitors"].mean()
    axes[0,2].plot([MONTHS[m][:3] for m in mv.index], mv.values,
                    marker="o", color="#EF476F", linewidth=2.5, markersize=7)
    axes[0,2].fill_between(range(len(mv)), mv.values, alpha=0.15, color="#EF476F")
    axes[0,2].set_title("Monthly Visitor Trend", fontweight="bold")
    axes[0,2].set_ylabel("Avg Visitors")
    axes[0,2].tick_params(axis="x", rotation=45)
    axes[0,2].set_facecolor("#f9f9f9")

    # 4 rating vs price scatter
    for level, grp in df.groupby("CrowdLevel"):
        axes[1,0].scatter(grp["Rating"], grp["Hotel_Price_INR"],
                           alpha=0.4, s=20, label=level, color=CROWD_COLORS[level])
    axes[1,0].set_title("Rating vs Hotel Price (by Crowd)", fontweight="bold")
    axes[1,0].set_xlabel("Rating"); axes[1,0].set_ylabel("Hotel Price (₹)")
    axes[1,0].legend(title="Crowd", fontsize=8)
    axes[1,0].set_facecolor("#f9f9f9")

    # 5 crowd pie
    cc = df["CrowdLevel"].value_counts()
    axes[1,1].pie(cc, labels=cc.index, autopct="%1.1f%%",
                   colors=["#FF6B6B","#FFD166","#06D6A0"],
                   startangle=90, wedgeprops={"edgecolor":"white","linewidth":2})
    axes[1,1].set_title("Crowd Level Distribution", fontweight="bold")

    # 6 correlation
    num_cols = ["Rating","Reviews","EntryFee","Visitors",
                "Distance_From_Taj_km","Temperature","Humidity","Hotel_Price_INR"]
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                ax=axes[1,2], square=True, annot_kws={"size":7},
                linewidths=0.5, linecolor="white")
    axes[1,2].set_title("Correlation Matrix", fontweight="bold")
    axes[1,2].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1,2].tick_params(axis="y", rotation=0,  labelsize=7)

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown('<div class="sec-hdr">Top Places by Average Rating</div>',
                unsafe_allow_html=True)
    top = (df.groupby("Place").agg(
        Type=("Type", lambda x: x.mode()[0]),
        Rating=("Rating","mean"), Visitors=("Visitors","mean"),
        Hotel=("Hotel_Price_INR","mean"), Fee=("EntryFee","mean"))
           .sort_values("Rating", ascending=False).reset_index())
    top.columns = ["Place","Type","Avg Rating","Avg Visitors","Hotel ₹/night","Entry ₹"]
    st.dataframe(top.style.format({
        "Avg Rating":"{:.2f}","Avg Visitors":"{:,.0f}",
        "Hotel ₹/night":"₹{:.0f}","Entry ₹":"₹{:.0f}",
    }).background_gradient(subset=["Avg Rating"], cmap="YlOrRd"),
    use_container_width=True, hide_index=True)


# ================================================================
#  PAGE: HOTEL PRICE PREDICTOR
# ================================================================
elif page == "💰  Hotel Price Predictor":

    st.markdown('<div class="sec-hdr">💰 Hotel Price Predictor</div>',
                unsafe_allow_html=True)
    st.caption("Fill all the inputs below and click **Predict** to get estimated hotel price per night.")

    with st.form("hotel_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Season & Crowd**")
            season = st.selectbox("Season of visit",
                ["Winter","Summer","Monsoon"],
                help="Winter (Oct–Mar) is peak season in Agra — highest prices")
            crowd = st.selectbox("Expected crowd level",
                ["Low","Medium","High"])
            budget_cat = st.selectbox("Budget category",
                ["Low","Medium","High"],
                help="Low=budget traveller, High=luxury traveller")

        with c2:
            st.markdown("**Place Details**")
            rating = st.slider("Place rating (1–5)", 3.5, 5.0, 4.5, 0.1)
            visitors = st.number_input("Expected monthly visitors",
                min_value=2000, max_value=60000, value=20000, step=1000)
            entry_fee = st.selectbox("Place entry fee (₹)",
                [0, 50, 100, 300, 600, 1100, 1500])

        with c3:
            st.markdown("**Weather & Day Type**")
            temperature = st.slider("Temperature (°C)", 10, 45, 22)
            humidity    = st.slider("Humidity (%)", 15, 95, 50)
            distance    = st.slider("Distance from Taj (km)", 0.5, 50.0, 5.0, 0.5)
            weekend     = st.checkbox("Weekend stay?")
            holiday     = st.checkbox("Public holiday?")

        submitted = st.form_submit_button(
            "🔍  Predict Hotel Price",
            type="primary", use_container_width=True)

    if submitted:
        # encode
        season_enc  = {"Monsoon":0,"Summer":1,"Winter":2}[season]
        crowd_enc   = {"High":0,"Low":1,"Medium":2}[crowd]
        budget_enc  = {"High":0,"Low":1,"Medium":2}[budget_cat]
        crowd_score = {"Low":0,"Medium":1,"High":2}[crowd]
        is_peak     = 1 if season == "Winter" else 0

        inp = np.array([[
            rating, entry_fee, visitors, distance,
            temperature, humidity, int(weekend), int(holiday),
            is_peak, crowd_score, season_enc, crowd_enc, budget_enc
        ]])
        price = round(float(price_model.predict(price_scaler.transform(inp))[0]), -1)

        badge_cls = ("badge-budget" if price < 1500
                     else "badge-mid" if price < 3000 else "badge-luxury")
        badge_lbl = ("🟢 Budget Stay" if price < 1500
                     else "🟡 Mid-Range Stay" if price < 3000 else "🔴 Luxury Stay")

        # metrics row
        r1, r2, r3 = st.columns(3)
        r1.metric("💰 Price / night",  f"₹{int(price):,}")
        r2.metric("🏷️ Category",       badge_lbl)
        r3.metric("📅 Season type",
                  "Peak Season 🌟" if is_peak else "Off-Peak Season")

        # big result box
        st.markdown(f"""
        <div class="result-box">
            <div class="result-label">Estimated Hotel Price Per Night in Agra</div>
            <div class="result-price">₹{int(price):,}</div>
            <br><span class="result-badge {badge_cls}">{badge_lbl}</span>
        </div>""", unsafe_allow_html=True)

        # breakdown
        with st.expander("📋 Price breakdown"):
            items = [
                ("Season",   season,
                 "+ premium (peak demand)" if season=="Winter" else "- discount (off-peak)"),
                ("Crowd",    crowd,
                 "+ high demand surcharge" if crowd=="High" else "standard rate"),
                ("Budget",   budget_cat,
                 "luxury hotel zone" if budget_cat=="High" else "budget zone"),
                ("Weekend",  str(bool(weekend)),
                 "+15% surcharge" if weekend else "no surcharge"),
                ("Holiday",  str(bool(holiday)),
                 "+10% surcharge" if holiday else "no surcharge"),
                ("Distance", f"{distance:.1f} km",
                 "prime location premium" if distance < 5 else "suburban rate"),
            ]
            for k, v, effect in items:
                st.write(f"• **{k}**: {v} → {effect}")

        # season comparison chart
        st.markdown("#### 📊 Price Comparison Across All 3 Seasons (same inputs)")
        rows = []
        for s_name, s_enc in [("Winter",2),("Summer",1),("Monsoon",0)]:
            s_inp = np.array([[
                rating, entry_fee, visitors, distance,
                temperature, humidity, int(weekend), int(holiday),
                1 if s_name=="Winter" else 0,
                crowd_score, s_enc, crowd_enc, budget_enc
            ]])
            s_price = round(float(price_model.predict(
                price_scaler.transform(s_inp))[0]), -1)
            rows.append({"Season": s_name, "Predicted Price (₹)": int(s_price)})

        sdf = pd.DataFrame(rows)
        fig2, ax2 = plt.subplots(figsize=(7, 3))
        bc = ["#FF6B6B" if s=="Winter" else
              "#FFD166" if s=="Summer" else "#06D6A0"
              for s in sdf["Season"]]
        bars2 = ax2.bar(sdf["Season"], sdf["Predicted Price (₹)"],
                         color=bc, edgecolor="white", width=0.45)
        for b, v in zip(bars2, sdf["Predicted Price (₹)"]):
            ax2.text(b.get_x()+b.get_width()/2,
                      b.get_height()+30, f"₹{v:,}",
                      ha="center", fontsize=11, fontweight="bold")
        ax2.set_title("Hotel Price by Season (your inputs)", fontweight="bold")
        ax2.set_ylabel("Price (₹)")
        ax2.set_facecolor("#f9f9f9"); fig2.patch.set_facecolor("#f9f9f9")
        st.pyplot(fig2); plt.close()


# ================================================================
#  PAGE: PLACE RECOMMENDER
# ================================================================
elif page == "📍  Place Recommender":

    st.markdown('<div class="sec-hdr">📍 Place Recommender</div>',
                unsafe_allow_html=True)
    st.caption("Select a place you want to visit. Get similar places via KNN + budget-filtered options.")

    c1, c2, c3 = st.columns(3)
    with c1:
        base_place  = st.selectbox("I want to visit...", ALL_PLACES)
    with c2:
        budget_max  = st.slider("Max hotel budget (₹/night)", 500, 6000, 2500, 100)
    with c3:
        pref_season = st.selectbox("Visiting in...", ["Winter","Summer","Monsoon"])

    type_filter = st.multiselect(
        "Filter recommendations by place type (optional)", ALL_TYPES)

    if st.button("🗺️  Get Recommendations", type="primary", use_container_width=True):
        # Selected place summary
        pdata = df[df["Place"] == base_place]
        i1,i2,i3,i4 = st.columns(4)
        i1.metric("⭐ Rating",       f"{pdata['Rating'].mean():.2f}")
        i2.metric("👥 Avg Visitors", f"{pdata['Visitors'].mean():,.0f}/month")
        i3.metric("🎟️ Entry Fee",   f"₹{pdata['EntryFee'].mean():.0f}")
        i4.metric("🏨 Avg Hotel",    f"₹{pdata['Hotel_Price_INR'].mean():.0f}/night")
        st.info(f"**Nearby:** {pdata['Nearby_Places'].iloc[0]}")

        # KNN similarity
        st.markdown("---")
        st.markdown("#### 🔵 Similar Places (KNN — Cosine Similarity)")
        idx = profile[profile["Place"]==base_place].index[0]
        dists, idxs = knn.kneighbors(X_rec[idx].reshape(1,-1), n_neighbors=6)
        count = 0
        for i, d in zip(idxs[0], dists[0]):
            rec = profile.iloc[i]
            if rec["Place"] == base_place: continue
            sim = (1-d)*100
            st.markdown(f"""
            <div class="rec-card">
                <span class="sim-badge">{sim:.1f}% similar</span>
                <h4>{rec['Place']}</h4>
                <p>🏷️ <b>Type:</b> {rec['Type']} &nbsp;|&nbsp;
                   ⭐ <b>Rating:</b> {rec['Avg_Rating']:.2f} &nbsp;|&nbsp;
                   🏨 <b>Hotel:</b> ₹{rec['Avg_Hotel_Price']:,.0f}/night &nbsp;|&nbsp;
                   🎟️ <b>Entry:</b> ₹{rec['Avg_EntryFee']:.0f}<br>
                   📍 <b>Nearby:</b> {rec['Nearby_Places']}</p>
            </div>""", unsafe_allow_html=True)
            count += 1
            if count >= 4: break

        # Budget-based
        st.markdown("---")
        st.markdown(f"#### 💚 Places Under ₹{budget_max:,}/night in {pref_season}")
        bdf = df[(df["Season"]==pref_season) &
                 (df["Hotel_Price_INR"]<=budget_max)].copy()
        if type_filter:
            bdf = bdf[bdf["Type"].isin(type_filter)]

        if bdf.empty:
            st.warning("No places found. Try increasing your budget or changing the season.")
        else:
            bres = (bdf.groupby("Place").agg(
                Type        =("Type",           lambda x: x.mode()[0]),
                Avg_Rating  =("Rating",          "mean"),
                Hotel_Price =("Hotel_Price_INR", "mean"),
                Avg_Visitors=("Visitors",        "mean"),
                Entry_Fee   =("EntryFee",        "mean"),
                Nearby      =("Nearby_Places",   "first"),
            ).sort_values(["Avg_Rating","Avg_Visitors"], ascending=[False,False])
            .head(8).reset_index())

            for _, row in bres.iterrows():
                cat = ("🟢 Budget" if row["Hotel_Price"]<1500
                       else "🟡 Mid-Range" if row["Hotel_Price"]<3000 else "🔴 Luxury")
                st.markdown(f"""
                <div class="rec-card">
                    <h4>{row['Place']} <small style="font-weight:400;color:#888">
                    ({row['Type']})</small></h4>
                    <p>⭐ <b>{row['Avg_Rating']:.2f}</b> &nbsp;|&nbsp;
                       🏨 ₹{row['Hotel_Price']:,.0f}/night {cat} &nbsp;|&nbsp;
                       🎟️ ₹{row['Entry_Fee']:.0f} entry &nbsp;|&nbsp;
                       👥 {row['Avg_Visitors']:,.0f}/month<br>
                       📍 {row['Nearby']}</p>
                </div>""", unsafe_allow_html=True)

        # Price chart
        st.markdown("---")
        st.markdown("#### 📊 Hotel Price Comparison — All Places")
        pc = df.groupby("Place")["Hotel_Price_INR"].mean().sort_values()
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        bc3 = ["#e2b96f" if p==base_place else "#2E86AB" for p in pc.index]
        ax3.barh(pc.index, pc.values, color=bc3, edgecolor="white")
        ax3.axvline(budget_max, color="red", linestyle="--",
                     linewidth=1.5, label=f"Your budget ₹{budget_max:,}")
        ax3.set_xlabel("Avg Hotel Price (₹)")
        ax3.set_title("Average Hotel Price per Place", fontweight="bold")
        ax3.set_facecolor("#f9f9f9"); fig3.patch.set_facecolor("#f9f9f9")
        ax3.legend(handles=[
            mpatches.Patch(color="#e2b96f", label=f"Selected: {base_place}"),
            mpatches.Patch(color="#2E86AB", label="Other places"),
            plt.Line2D([0],[0],color="red",linestyle="--",
                        label=f"Budget ₹{budget_max:,}")
        ])
        plt.tight_layout()
        st.pyplot(fig3); plt.close()


# ================================================================
#  PAGE: CROWD FORECAST
# ================================================================
elif page == "👥  Crowd Forecast":

    st.markdown('<div class="sec-hdr">👥 Crowd Level Forecast</div>',
                unsafe_allow_html=True)
    st.caption("Know before you go — predict how crowded your destination will be.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Your Visit Details")
        c_place   = st.selectbox("Tourist place", ALL_PLACES)
        c_month   = st.selectbox("Month of visit",
            list(MONTHS.keys()), format_func=lambda m: MONTHS[m], index=11)
        c_weekend = st.checkbox("Weekend visit?")
        c_holiday = st.checkbox("Public holiday?")
        predict_btn = st.button("🔮  Predict Crowd Level",
                                 type="primary", use_container_width=True)

    with col2:
        st.markdown("#### Season Reference")
        c_season = ("Winter" if c_month in [10,11,12,1,2,3]
                    else "Summer" if c_month in [4,5,6] else "Monsoon")
        if c_season == "Winter":
            st.success(f"**{MONTHS[c_month]}** → **Winter** — Peak tourist season. Expect high crowd.")
        elif c_season == "Summer":
            st.warning(f"**{MONTHS[c_month]}** → **Summer** — Hot season. Fewer tourists.")
        else:
            st.info(f"**{MONTHS[c_month]}** → **Monsoon** — Rainy season. Moderate crowd.")

        st.markdown("**Seasonal crowd guide:**")
        cal = pd.DataFrame([
            {"Month": MONTHS[m][:3],
             "Season": ("Winter" if m in [10,11,12,1,2,3]
                        else "Summer" if m in [4,5,6] else "Monsoon"),
             "Crowd": ("🔴 High" if m in [10,11,12,1,2,3]
                       else "🟡 Medium" if m in [4,5,6] else "🟢 Low")}
            for m in range(1,13)
        ])
        st.dataframe(cal, hide_index=True, use_container_width=True)

    if predict_btn:
        prows = df[df["Place"]==c_place]
        avg   = prows.mean(numeric_only=True)
        type_enc_v = profile[profile["Place"]==c_place]["Type_enc"].values[0]
        season_enc = {"Monsoon":0,"Summer":1,"Winter":2}[c_season]
        is_peak    = 1 if c_season=="Winter" else 0

        inp_c = np.array([[
            avg["Rating"], avg["EntryFee"], avg["Visitors"],
            avg["Distance_From_Taj_km"], avg["Temperature"],
            avg["Humidity"], int(c_weekend), int(c_holiday),
            is_peak, season_enc, type_enc_v
        ]])

        c_pred  = crowd_model.predict(inp_c)[0]
        c_probs = crowd_model.predict_proba(inp_c)[0]
        classes = crowd_model.classes_

        advice = {
            "Low":    ("✅ Great time to visit!",
                       "Short queues. Peaceful experience. Best for photography."),
            "Medium": ("⚠️ Moderate crowd expected.",
                       "Arrive before 9 AM. Book tickets online in advance."),
            "High":   ("❌ Very crowded — plan carefully!",
                       "Book tickets well in advance. Visit at opening (6 AM). "
                       "Avoid Fridays and public holidays if possible."),
        }[c_pred]

        st.markdown("---")
        cr1, cr2, cr3 = st.columns(3)
        cr1.metric("📍 Place",  c_place)
        cr2.metric("📅 Month",  MONTHS[c_month])
        cr3.metric("🌤️ Season", c_season)

        badge_cls = {"High":"crowd-high","Medium":"crowd-medium","Low":"crowd-low"}[c_pred]
        st.markdown(f"""
        <div style="text-align:center;padding:1.5rem;background:#f8f9fa;
                    border-radius:14px;margin:1rem 0;border:1px solid #e0e0e0;">
            <span class="{badge_cls}">Crowd Level: {c_pred}</span>
            <div style="font-size:1.1rem;font-weight:600;margin-top:12px;">{advice[0]}</div>
            <div style="color:#666;margin-top:6px;font-size:.9rem;">{advice[1]}</div>
        </div>""", unsafe_allow_html=True)

        # probability bars
        st.markdown("#### 📊 Probability for Each Crowd Level")
        prob_dict = dict(zip(classes, c_probs))
        fig4, ax4 = plt.subplots(figsize=(8, 3))
        for i, lvl in enumerate(["Low","Medium","High"]):
            p = prob_dict.get(lvl, 0)
            ax4.barh(lvl, p*100, color=CROWD_COLORS[lvl], edgecolor="white", height=0.5)
            ax4.text(p*100+0.5, i, f"{p*100:.1f}%", va="center",
                      fontsize=11, fontweight="bold")
        ax4.set_xlabel("Probability (%)")
        ax4.set_xlim(0, 115)
        ax4.set_title(f"Crowd Probability — {c_place}, {MONTHS[c_month]}",
                       fontweight="bold")
        ax4.set_facecolor("#f9f9f9"); fig4.patch.set_facecolor("#f9f9f9")
        plt.tight_layout()
        st.pyplot(fig4); plt.close()

        # full year chart
        st.markdown(f"#### 📅 Full Year Crowd Forecast — {c_place}")
        year_preds = []
        for m in range(1, 13):
            s = ("Winter" if m in [10,11,12,1,2,3]
                 else "Summer" if m in [4,5,6] else "Monsoon")
            s_enc = {"Monsoon":0,"Summer":1,"Winter":2}[s]
            pk    = 1 if s=="Winter" else 0
            m_inp = np.array([[
                avg["Rating"], avg["EntryFee"], avg["Visitors"],
                avg["Distance_From_Taj_km"], avg["Temperature"],
                avg["Humidity"], 0, 0, pk, s_enc, type_enc_v
            ]])
            m_pred = crowd_model.predict(m_inp)[0]
            year_preds.append({"Month":MONTHS[m][:3], "Crowd":m_pred})

        ydf = pd.DataFrame(year_preds)
        ydf["Crowd_Num"] = ydf["Crowd"].map({"Low":1,"Medium":2,"High":3})
        fig5, ax5 = plt.subplots(figsize=(12, 3))
        ax5.bar(ydf["Month"], ydf["Crowd_Num"],
                 color=[CROWD_COLORS[c] for c in ydf["Crowd"]],
                 edgecolor="white", width=0.6)
        ax5.set_yticks([1,2,3])
        ax5.set_yticklabels(["Low","Medium","High"])
        ax5.set_title(f"Monthly Crowd Forecast — {c_place}", fontweight="bold")
        ax5.set_facecolor("#f9f9f9"); fig5.patch.set_facecolor("#f9f9f9")
        ax5.legend(handles=[
            mpatches.Patch(color=CROWD_COLORS[k], label=k)
            for k in ["Low","Medium","High"]
        ], loc="upper right")
        plt.tight_layout()
        st.pyplot(fig5); plt.close()


# ================================================================
#  PAGE: DATA EXPLORER
# ================================================================
elif page == "📊  Data Explorer":

    st.markdown('<div class="sec-hdr">📊 Dataset Explorer</div>',
                unsafe_allow_html=True)
    st.caption("Browse and filter the full 1,200-row Agra tourism dataset.")

    f1, f2, f3 = st.columns(3)
    with f1:
        fp = st.multiselect("Places", ALL_PLACES,
                             default=["Taj Mahal","Agra Fort"])
    with f2:
        fs = st.multiselect("Seasons", ["Winter","Summer","Monsoon"],
                             default=["Winter"])
    with f3:
        fc = st.multiselect("Crowd Level", ["Low","Medium","High"],
                             default=["Low","Medium","High"])

    fdf = df.copy()
    if fp: fdf = fdf[fdf["Place"].isin(fp)]
    if fs: fdf = fdf[fdf["Season"].isin(fs)]
    if fc: fdf = fdf[fdf["CrowdLevel"].isin(fc)]

    st.metric("Rows shown", f"{len(fdf):,}")

    show_cols = ["Place","Type","Rating","Visitors","EntryFee","Season","Month",
                 "CrowdLevel","Temperature","Humidity","Hotel_Price_INR","Nearby_Places"]
    st.dataframe(fdf[show_cols].sort_values("Rating", ascending=False),
                  use_container_width=True, hide_index=True)

    st.download_button("⬇️ Download filtered data as CSV",
                        fdf[show_cols].to_csv(index=False),
                        "agra_filtered.csv", "text/csv")

    st.markdown("---")
    st.markdown('<div class="sec-hdr">Summary by Place</div>',
                unsafe_allow_html=True)
    summ = (df.groupby("Place").agg(
        Type=("Type", lambda x: x.mode()[0]),
        Rating=("Rating","mean"), Visitors=("Visitors","mean"),
        Hotel=("Hotel_Price_INR","mean"), Fee=("EntryFee","mean"),
        Reviews=("Reviews","mean"))
    .sort_values("Rating", ascending=False).reset_index())
    summ.columns = ["Place","Type","Avg Rating","Avg Visitors","Hotel ₹/night","Entry ₹","Avg Reviews"]
    st.dataframe(summ.style.format({
        "Avg Rating":"{:.2f}","Avg Visitors":"{:,.0f}",
        "Hotel ₹/night":"₹{:.0f}","Entry ₹":"₹{:.0f}","Avg Reviews":"{:,.0f}",
    }).background_gradient(subset=["Avg Rating"], cmap="YlOrRd"),
    use_container_width=True, hide_index=True)


# ================================================================
#  PAGE: MODEL PERFORMANCE
# ================================================================
elif page == "📈  Model Performance":

    st.markdown('<div class="sec-hdr">📈 Model Performance</div>',
                unsafe_allow_html=True)

    tab_hotel, tab_crowd = st.tabs(["🏨 Hotel Price Model", "👥 Crowd Model"])

    with tab_hotel:
        st.markdown("#### Random Forest Regressor — Hotel Price Prediction")
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("R² Score",    "0.9216")
        m2.metric("MAE",         "₹162")
        m3.metric("Model used",  "Random Forest")
        m4.metric("Train size",  "960 rows (80%)")

        st.info("**R² = 0.9216** means the model explains 92.16% of price variation — excellent accuracy.\n\n"
                "**MAE = ₹162** means average prediction error is only ₹162 on a range of ₹360–₹5,610.")

        st.markdown("---")
        st.markdown("#### Feature Importance & Actual vs Predicted")
        try:
            st.image("hotel_model_charts.png", use_container_width=True)
        except Exception:
            # rebuild charts if png not in folder
            st.info("Charts will appear here after running the notebook Cell 11.")

        st.markdown("---")
        with st.expander("📋 All 3 models compared"):
            st.dataframe(pd.DataFrame({
                "Model":["Linear Regression","Random Forest","Gradient Boosting"],
                "R² Score":[0.71, 0.9216, 0.89],
                "MAE (₹)":[412, 162, 198],
                "RMSE (₹)":[540, 234, 271],
            }).style.highlight_max(subset=["R² Score"], color="#d4edda")
              .highlight_min(subset=["MAE (₹)","RMSE (₹)"], color="#d4edda"),
            hide_index=True, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 13 Features Used for Hotel Price Prediction")
        feat_df = pd.DataFrame({
            "Feature":["Rating","EntryFee","Visitors","Distance_From_Taj_km",
                        "Temperature","Humidity","Weekend","Holiday",
                        "Is_Peak_Season","Crowd_Score","Season_enc",
                        "CrowdLevel_enc","Budget_Category_enc"],
            "Why it matters":[
                "Higher rated places attract premium hotels",
                "Expensive monuments = prestigious area = higher hotel prices",
                "More visitors = more demand = prices rise",
                "Closer to Taj = city centre = prime location premium",
                "Extreme heat/cold affects tourist demand",
                "Monsoon humidity reduces occupancy",
                "Weekends always have higher prices",
                "Holidays spike demand significantly",
                "Winter peak season = highest demand period",
                "Combined crowd pressure score",
                "Seasonal pricing pattern",
                "Crowd level directly drives prices",
                "Budget class shapes hotel tier selection",
            ]
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with tab_crowd:
        st.markdown("#### Random Forest Classifier — Crowd Level Prediction")
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Accuracy",   "100%")
        m2.metric("Classes",    "3  (Low / Medium / High)")
        m3.metric("Model used", "Random Forest")
        m4.metric("Train size", "960 rows (80%)")

        st.success("**100% accuracy** — the crowd patterns in Agra follow very strong seasonal "
                   "rules that the model learns perfectly.")

        st.markdown("---")
        st.markdown("#### EDA Charts")
        try:
            st.image("eda_charts.png", use_container_width=True)
        except Exception:
            st.info("Charts will appear here after running the notebook Cell 7.")

        with st.expander("🧠 11 features used for crowd prediction"):
            st.write("""
1. **Rating** — higher rated places attract more crowd
2. **EntryFee** — proxy for place prestige
3. **Visitors** — historical monthly visitor count
4. **Distance_From_Taj_km** — central locations attract more crowd
5. **Temperature** — extreme weather reduces crowd
6. **Humidity** — monsoon humidity reduces footfall
7. **Weekend** — weekends = more crowd
8. **Holiday** — public holidays = maximum crowd
9. **Is_Peak_Season** — Winter = peak tourist season
10. **Season_enc** — season encoded as number
11. **Type_enc** — place type encoded as number
            """)
