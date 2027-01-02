import pickle                                          
import pandas as pd                                    
import matplotlib.pyplot as plt                        
import streamlit as st                                 
from sklearn.preprocessing import StandardScaler     
from sklearn.model_selection import train_test_split   
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Student Dashboard", page_icon="🎓", layout="wide")


st.markdown("""<style>
[data-testid="stSidebar"] {background-color: #1e1b3a;}
[data-testid="stSidebar"] * {color: white;}
</style>""", unsafe_allow_html=True)                   # dark sidebar

raw = pd.read_csv("data/student-mat.csv", sep=";")    
with open("model_pickle", "rb") as f:                  
    model = pickle.load(f)

# cleaning aur preprocessing ----
clean = raw.dropna().drop_duplicates()
for col in ["freetime","goout","Dalc","Walc","health","absences","G1","G2","G3"]:
    q1, q3 = clean[col].quantile(0.25), clean[col].quantile(0.75)
    gap = 1.5 * (q3 - q1)
    clean = clean[(clean[col] >= q1 - gap) & (clean[col] <= q3 + gap)]   

def encode(data):                                    
    data = data.drop(columns=["sex", "age", "romantic"])
    for col in ["schoolsup","famsup","paid","activities","nursery","higher","internet"]:
        data[col] = data[col].map({"yes": 1, "no": 0})
    return pd.get_dummies(data, columns=["school","address","famsize","Pstatus",
                          "Mjob","Fjob","reason","guardian"], drop_first=True, dtype=int)

scale_cols = ["absences", "G1", "G2", "studytime", "traveltime"]
train_data = encode(clean)
scaler = StandardScaler()
train_data[scale_cols] = scaler.fit_transform(train_data[scale_cols])
X, y = train_data.drop(columns="G3"), train_data["G3"]

def predict(students):                                 
    students = students.reindex(columns=raw.columns)   
    both = encode(pd.concat([raw, students]))          
    x = both.drop(columns="G3").iloc[len(raw):].copy() 
    x[scale_cols] = scaler.transform(x[scale_cols])    
    x.columns = model.feature_names_in_                
    return model.predict(x)

def draw(fig):
    st.pyplot(fig)
    plt.close(fig)

#####Dashboard####
st.sidebar.title("🎓 Student Performance")
page = st.sidebar.radio("Menu", ["Overview", "Data Analysis", "Model Performance",
                                 "Prediction", "Risk Analysis", "About"])
st.title("📈 Student Performance Early Warning System")

if page == "Overview":
    a, b, c = st.columns(3)
    a.metric("👥 Total Students", len(raw), border=True)
    b.metric("⭐ Average Final Grade", f"{raw['G3'].mean():.2f} / 20", border=True)
    c.metric("🏆Highest Grade", f"{raw["G3"].max()}", border=True)
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Grade Distribution")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(raw["G3"], bins=range(0, 22), color="#7c4dff", edgecolor="white")
        ax.set_xlabel("Final Grade (G3)")
        ax.set_ylabel("Students")
        draw(fig)
    with right.container(border=True):
        st.subheader("Study Time vs Grade")
        avg = raw.groupby("studytime")["G3"].mean()
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(avg.index, avg.values, color="#7c4dff")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Study Time Category")
        ax.set_ylabel("Average G3")
        draw(fig)

elif page == "Data Analysis":
    col = st.selectbox("Select the Features", ["G1","G2","absences","failures","health","Dalc","Walc"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(raw[col], raw["G3"], color="#7c4dff")   
    ax.set_xlabel(col)
    ax.set_ylabel("G3")
    draw(fig)
    st.dataframe(raw)

elif page == "Model Performance":
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=100)
    rows = []
    for name, m in [("Linear Regression", LinearRegression()),
                    ("Decision Tree", DecisionTreeRegressor(random_state=42)),
                    ("Random Forest", RandomForestRegressor(random_state=42))]:
        m.fit(X_train, y_train)                       
        rows.append({"Model": name, "Train R2": m.score(X_train, y_train),
                     "Test R2": m.score(X_test, y_test)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"after outlier removal {len(clean)} students par.")

elif page == "Prediction":
    st.subheader("Student Grade Prediction")
    file = st.file_uploader("Upload Student Data (same columns, ; se alag)", type="csv")
    students = pd.read_csv(file, sep=";") if file else raw   
    result = students.copy()
    result["Predicted G3"] = predict(students)
    result["Risk"] = result["Predicted G3"].apply(lambda g: "High" if g < 10 else "Low")
    st.dataframe(result[["Predicted G3", "Risk"] + list(students.columns)])
    st.download_button("Download Report", result.to_csv(index=False), "report.csv")

elif page == "Risk Analysis":
    high = raw[predict(raw) < 10]                      
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.pie([len(raw) - len(high), len(high)], labels=["Low", "High"],
           colors=["#22a06b", "#f29a2e"], autopct="%1.1f%%", wedgeprops={"width": 0.4})
    st.pyplot(fig, width="content")
    plt.close(fig)
    st.subheader(f"Predicted At-Risk Students: {len(high)}")
    st.dataframe(high[["G1", "G2", "absences", "failures", "G3"]])

else:
    st.write("Analyze student performance and identify students who may need academic support.")
    st.write("Dataset: UCI Student Performance (Secondary School - Mathematics).")