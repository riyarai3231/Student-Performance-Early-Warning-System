#IMPORT LIBRARIES
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


st.set_page_config(
    page_title="Student Dashboard",
    page_icon="🎓",
    layout="wide"
)

# Sidebar design
st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #1e1b3a;
}
[data-testid="stSidebar"] * {
    color: white;
}
</style>
""", unsafe_allow_html=True)



raw = pd.read_csv("data/student-mat.csv", sep=";")

with open("model_pickle", "rb") as f:
    model = pickle.load(f)


clean = raw.dropna()
clean = clean.drop_duplicates()

# Remove outliers
columns = [
    "freetime", "goout", "Dalc", "Walc",
    "health", "absences", "G1", "G2", "G3"
]

for col in columns:

    q1 = clean[col].quantile(0.25)
    q3 = clean[col].quantile(0.75)

    gap = q3 - q1

    lower = q1 - 1.5 * gap
    upper = q3 + 1.5 * gap

    clean = clean[
        (clean[col] >= lower) &
        (clean[col] <= upper)
    ]


# DATA PREPROCESSING

def encode(data):

    data = data.copy()

    # Remove unnecessary columns
    data = data.drop(columns=["sex", "age", "romantic"])

    # Convert yes/no into 1/0
    yes_no = [
        "schoolsup", "famsup", "paid",
        "activities", "nursery", "higher", "internet"
    ]

    for col in yes_no:
        data[col] = data[col].map({
            "yes": 1,
            "no": 0
        })


    data = pd.get_dummies(
        data,
        columns=[
            "school", "address", "famsize", "Pstatus",
            "Mjob", "Fjob", "reason", "guardian"
        ],
        drop_first=True,
        dtype=int
    )

    return data


#scaling
scale_cols = [
    "absences", "G1", "G2",
    "studytime", "traveltime"
]

train_data = encode(clean)


scaler = StandardScaler()

train_data[scale_cols] = scaler.fit_transform(
    train_data[scale_cols]
)

X = train_data.drop(columns="G3")
y = train_data["G3"]



# PREDICTION FUNCTION


def predict(students):

    students = students.copy()

    required = [col for col in raw.columns if col != "G3"]

    missing = [col for col in required if col not in students.columns]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    if "G3" not in students.columns:
        students["G3"] = 0

    students = students.reindex(columns=raw.columns)

    both = pd.concat([raw, students], ignore_index=True)

    both = encode(both)

    x = both.drop(columns="G3").iloc[len(raw):].copy()

    x[scale_cols] = scaler.transform(x[scale_cols])

    x = x.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    return model.predict(x)


def draw(fig):

    st.pyplot(fig)
    plt.close(fig)



#  SIDEBAR MENU

st.sidebar.title("🎓 Student Performance")

page = st.sidebar.radio(
    "Menu",
    [
        "Overview",
        "Data Analysis",
        "Model Performance",
        "Prediction",
        "Risk Analysis",
        "About"
    ]
)

st.title("📈 Student Performance Early Warning System")



if page == "Overview":

    a, b, c = st.columns(3)

    a.metric(
        "👥 Total Students",
        len(raw),
        border=True
    )

    b.metric(
        "⭐ Average Final Grade",
        f"{raw['G3'].mean():.2f} / 20",
        border=True
    )

    c.metric(
        "🏆 Highest Grade",
        raw["G3"].max(),
        border=True
    )

    left, right = st.columns(2)

    # Grade Distribution
    with left.container(border=True):

        st.subheader("Grade Distribution")

        fig, ax = plt.subplots(figsize=(6, 3))

        ax.hist(
            raw["G3"],
            bins=range(0, 22),
            color="#7c4dff",
            edgecolor="white"
        )

        ax.set_xlabel("Final Grade (G3)")
        ax.set_ylabel("Students")

        draw(fig)

    
    with right.container(border=True):

        st.subheader("Study Time vs Grade")

        avg = raw.groupby("studytime")["G3"].mean()

        fig, ax = plt.subplots(figsize=(6, 3))

        ax.bar(
            avg.index,
            avg.values,
            color="#7c4dff"
        )

        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Study Time Category")
        ax.set_ylabel("Average G3")

        draw(fig)


elif page == "Data Analysis":

    st.subheader("Student Data Analysis")

    col = st.selectbox(
        "Select the Feature",
        [
            "G1", "G2", "absences",
            "failures", "health", "Dalc", "Walc"
        ]
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.scatter(
        raw[col],
        raw["G3"],
        color="#7c4dff"
    )

    ax.set_xlabel(col)
    ax.set_ylabel("Final Grade (G3)")

    draw(fig)

    st.subheader("Student Dataset")

    st.dataframe(raw, use_container_width=True)



elif page == "Model Performance":

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=100
    )

    models = [
        ("Linear Regression", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(random_state=42)),
        ("Random Forest", RandomForestRegressor(random_state=42))
    ]

    results = []

    for name, m in models:

    
        m.fit(X_train, y_train)

    
        results.append({
            "Model": name,
            "Train R2": m.score(X_train, y_train),
            "Test R2": m.score(X_test, y_test)
        })

    st.dataframe(
        pd.DataFrame(results),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        f"After outlier removal: {len(clean)} students."
    )

# PREDICTION AND UPLOAD ANALYSIS

elif page == "Prediction":

    st.subheader("Student Grade Prediction")

    # Upload CSV file
    file = st.file_uploader(
        "Upload Student Data",
        type="csv"
    )

    if file is not None:

        students = pd.read_csv(file, sep=";")
        st.success("Dataset uploaded successfully!")

    else:

        students = raw

    try:

    
        result = students.copy()

        result["Predicted G3"] = predict(students)

    
        result["Risk"] = result["Predicted G3"].apply(
            lambda g: "High" if g < 10 else "Low"
        )

    
        st.subheader("Student Performance Summary")

        a, b, c = st.columns(3)

        a.metric(
            "Total Students",
            len(result),
            border=True
        )

        b.metric(
            "Average Predicted Grade",
            f"{result['Predicted G3'].mean():.2f}",
            border=True
        )

        c.metric(
            "Highest Predicted Grade",
            f"{result['Predicted G3'].max():.2f}",
            border=True
        )

    
        st.subheader("Predicted Grade Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            result["Predicted G3"],
            bins=10,
            color="#7c4dff",
            edgecolor="white"
        )

        ax.set_xlabel("Predicted Grade")
        ax.set_ylabel("Number of Students")

        draw(fig)

        
        st.subheader("Student Risk Analysis")

        high = (result["Risk"] == "High").sum()
        low = (result["Risk"] == "Low").sum()

        left, right = st.columns(2)

        with left:

            fig, ax = plt.subplots(figsize=(5, 4))

            ax.pie(
                [low, high],
                labels=["Low Risk", "High Risk"],
                colors=["#22a06b", "#f29a2e"],
                autopct="%1.1f%%",
                wedgeprops={"width": 0.4}
            )

            draw(fig)

        with right:

            st.metric("Low Risk Students", low)
            st.metric("High Risk Students", high)

        
        st.subheader("Student Prediction Details")

        st.dataframe(
            result[["Predicted G3", "Risk"] + list(students.columns)],
            use_container_width=True
        )

        # Download report
        st.download_button(
            "Download Prediction Report",
            result.to_csv(index=False),
            "student_prediction_report.csv",
            "text/csv"
        )

    except Exception as e:

        st.error(f"Error: {e}")


#  RISK ANALYSIS


elif page == "Risk Analysis":

    try:

    
        high = raw[predict(raw) < 10]

        low_count = len(raw) - len(high)

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.pie(
            [low_count, len(high)],
            labels=["Low Risk", "High Risk"],
            colors=["#22a06b", "#f29a2e"],
            autopct="%1.1f%%",
            wedgeprops={"width": 0.4}
        )

        draw(fig)

        st.subheader(
            f"Predicted At-Risk Students: {len(high)}"
        )

        st.dataframe(
            high[["G1", "G2", "absences", "failures", "G3"]]
        )

    except Exception as e:

        st.error(f"Error: {e}")


else:

    st.subheader("About This Project")

    st.write(
        "This project analyzes student performance "
        "and predicts final grades using Machine Learning."
    )

    st.write(
        "It also identifies students who may need "
        "additional academic support."
    )

    st.write(
        "Dataset: UCI Student Performance "
        "(Secondary School - Mathematics)."
    )
