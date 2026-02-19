import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import datetime


# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ---------------- Custom UI ----------------
st.markdown("""
<style>

body{
background:linear-gradient(135deg,#0f2027,#203a43,#2c5364);
color:white;
font-family: 'Segoe UI', sans-serif;
}

h1,h2,h3{
color:#38f9d7;
text-shadow:0px 0px 5px cyan;
}

.card{
background:rgba(255,255,255,0.08);
backdrop-filter:blur(15px);
padding:20px;
border-radius:18px;
margin:10px;
box-shadow:0px 0px 20px rgba(56,249,215,0.5);
text-align:center;
transition:0.3s;
}

.card:hover{
transform:scale(1.05);
}

.badge{
padding:6px 12px;
border-radius:20px;
font-size:14px;
}

.high{
background:#ff4b4b;
}

.low{
background:#00e676;
color:black;
}

.sidebar .sidebar-content{
background:linear-gradient(180deg,#141e30,#243b55);
}

</style>
""",unsafe_allow_html=True)


# ---------------- Users ----------------
USERS = {
    "teacher":{"password":"1234","role":"Teacher"},
    "student":{"password":"1111","role":"Student"}
}


# ---------------- Session ----------------
if "login" not in st.session_state:

    st.session_state.login = False
    st.session_state.role = ""
    st.session_state.user = ""
    st.session_state.login_time = ""



# ---------------- Login Page ----------------
if not st.session_state.login:

    st.markdown("<h1 style='text-align:center'>🔐 Student Performance Prediction Login</h1>",True)

    col1,col2,col3 = st.columns([1,2,1])

    with col2:

        st.markdown("<div class='card'>",True)

        user = st.text_input("👤 Username")
        pwd = st.text_input("🔑 Password",type="password")

        if st.button("🚀 Login",use_container_width=True):

            if user in USERS and USERS[user]["password"]==pwd:

                st.session_state.login=True
                st.session_state.user=user
                st.session_state.role=USERS[user]["role"]
                st.session_state.login_time=datetime.now()

                st.success("Welcome "+user+" 🎉")
                st.rerun()

            else:
                st.error("Wrong Credentials ❌")

        st.markdown("</div>",True)

    st.stop()



# ---------------- Load Model ----------------
try:
    model = joblib.load("student_model.pkl")
except:
    st.warning("⚠ ML Model Not Found")
    model=None



# ---------------- Load Dataset ----------------
data = pd.read_csv("student_data.csv")
data.columns = data.columns.str.strip()



# ---------------- Prediction ----------------
if model:

    try:
        X=data[["marks","attendance","study_hours"]]
        probs=model.predict_proba(X)

        data["fail_prob"]=probs[:,0]

    except:
        data["fail_prob"]=0.25

else:
    data["fail_prob"]=0.25



# ---------------- Risk ----------------
data["Risk"]=data["fail_prob"].apply(
    lambda x:"High Risk" if x>0.6 else "Low Risk"
)



# ---------------- Score & Rank ----------------
data["score"]=(
    data["marks"]*0.5+
    data["attendance"]*0.3+
    data["study_hours"]*0.2
)

data["rank"]=data["score"].rank(ascending=False)



# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🎯 Control Panel")

menu=st.sidebar.radio(
    "",
    ["🏠 Dashboard","📊 Analysis","🔮 Prediction","👤 Profile","ℹ️ About"]
)

st.sidebar.markdown("---")

st.sidebar.info(f"""
👤 {st.session_state.user}  
🎓 {st.session_state.role}  
⏰ {st.session_state.login_time.strftime("%H:%M")}
""")



# =====================================================
# DASHBOARD
# =====================================================

if menu=="🏠 Dashboard":

    st.markdown("## 🚀 Student Performance Prediction Dashboard")


    c1,c2,c3,c4=st.columns(4)

    c1.markdown(f"<div class='card'>👩‍🎓 Students<br><h2>{len(data)}</h2></div>",True)

    c2.markdown(f"<div class='card'>⚠️ High Risk<br><h2>{len(data[data['Risk']=='High Risk'])}</h2></div>",True)

    c3.markdown(f"<div class='card'>🏆 Topper<br><h2>{data.sort_values('rank').iloc[0]['name']}</h2></div>",True)

    c4.markdown(f"<div class='card'>📚 Avg Marks<br><h2>{round(data['marks'].mean(),1)}</h2></div>",True)


    st.subheader("📋 Student Performance Database")

    search=st.text_input("🔍 Search Student")

    if search:
        show=data[data["name"].str.contains(search,case=False)]
    else:
        show=data

    st.dataframe(show,use_container_width=True)



# =====================================================
# ANALYSIS
# =====================================================

elif menu=="📊 Analysis":

    st.markdown("## 📈 Performance Analysis & Visualization")

    chart_type = st.selectbox(
        "📊 Select Graph Type",
        [
            "Scatter: Marks vs Study Hours",
            "Scatter: Attendance vs Marks",
            "Line: Marks Trend",
            "Bar: Average Marks",
            "Histogram: Marks Distribution",
            "Box Plot: Marks Spread"
        ]
    )


    # Scatter: Marks vs Study Hours
    if chart_type == "Scatter: Marks vs Study Hours":

        fig, ax = plt.subplots()
        ax.scatter(data["study_hours"], data["marks"])
        ax.set_xlabel("Study Hours")
        ax.set_ylabel("Marks")
        ax.set_title("Marks vs Study Hours")

        st.pyplot(fig)


    # Scatter: Attendance vs Marks
    elif chart_type == "Scatter: Attendance vs Marks":

        fig, ax = plt.subplots()
        ax.scatter(data["attendance"], data["marks"])
        ax.set_xlabel("Attendance")
        ax.set_ylabel("Marks")
        ax.set_title("Attendance vs Marks")

        st.pyplot(fig)


    # Line Chart: Marks Trend
    elif chart_type == "Line: Marks Trend":

        sorted_data = data.sort_values("marks")

        fig, ax = plt.subplots()
        ax.plot(sorted_data["name"], sorted_data["marks"], marker="o")
        ax.set_xlabel("Student")
        ax.set_ylabel("Marks")
        ax.set_title("Marks Trend")
        plt.xticks(rotation=90)

        st.pyplot(fig)


    # Bar Chart: Average Marks
    elif chart_type == "Bar: Average Marks":

        avg_marks = data.groupby("name")["marks"].mean()

        fig, ax = plt.subplots()
        avg_marks.plot(kind="bar", ax=ax)
        ax.set_xlabel("Student")
        ax.set_ylabel("Average Marks")
        ax.set_title("Average Marks per Student")
        plt.xticks(rotation=90)

        st.pyplot(fig)


    # Histogram: Marks Distribution
    elif chart_type == "Histogram: Marks Distribution":

        fig, ax = plt.subplots()
        ax.hist(data["marks"], bins=10)
        ax.set_xlabel("Marks")
        ax.set_ylabel("Frequency")
        ax.set_title("Marks Distribution")

        st.pyplot(fig)


    # Box Plot: Marks Spread
    elif chart_type == "Box Plot: Marks Spread":

        fig, ax = plt.subplots()
        ax.boxplot(data["marks"])
        ax.set_ylabel("Marks")
        ax.set_title("Marks Spread")

        st.pyplot(fig)



# =====================================================
# PREDICTION
# =====================================================

elif menu=="🔮 Prediction":

    st.markdown("## 🤖 Student Performance Prediction Panel")


    name=st.selectbox("Select Student",data["name"])

    s=data[data["name"]==name].iloc[0]


    st.markdown("### 📄 Student Performance Report")

    st.write(s)


    prob=round(s["fail_prob"],2)

    st.metric("Fail Risk",prob)


    st.progress(min(prob,1.0))


    if prob>0.6:
        st.markdown("<span class='badge high'>High Risk</span>",True)
    else:
        st.markdown("<span class='badge low'>Low Risk</span>",True)



# =====================================================
# PROFILE
# =====================================================

elif menu=="👤 Profile":

    st.markdown("## 👩‍💻 User Profile")

    st.success(f"""
Name : {st.session_state.user}
Role : {st.session_state.role}
Login Time : {st.session_state.login_time}
""")



# =====================================================
# ABOUT
# =====================================================

elif menu=="ℹ️ About":

    st.markdown("## 📌 About Project")

    st.write("""
🎓 Student Performance Prediction System

✔ Machine Learning  
✔ Streamlit Dashboard  
✔ Data Analytics  
✔ AI Risk Detection  

Developed By: Shilpa 💙
""")



# ---------------- Logout ----------------
st.sidebar.markdown("---")

if st.sidebar.button("🚪 Logout"):

    st.session_state.login=False
    st.rerun()