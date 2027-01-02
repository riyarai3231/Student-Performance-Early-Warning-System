import pandas as pd
df = pd.read_csv("data/student-mat.csv", sep=";")
print(df.head())

print("Dataset Shape:",df.shape)
print("Column Names:", df.columns)
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")   # MISSING VALUES = 0
print(df.isnull().sum())

print("\nduplicate Records:")
print(df.duplicated().sum())   # Duplicate records = 0
print(df["G3"].describe())

print("\n Categorical column values:")

categorical_columns = [
    "school", "sex", "address", "famsize",
    "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher",
    "internet", "romantic"
]

for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].value_counts())

# Stage 2

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

#sns.set_theme(style="whitegrid", palette="muted")
#plt.rcParams["figure.figsize"]=(5,3)

num_cols = [
"freetime","goout","Dalc","Walc","health","absences","G1","G2","G3"
]
df[num_cols].describe()

#for col in num_cols:
    #sns.histplot(df[col],bins=30, kde=True, color="#6C63FF", edgecolor="white")
    #plt.title("Distribution of" +col)
    #plt.show()

#count plots: one bar  chart per categorical column

#for col in categorical_columns:
    #sns.countplot(data=df, x=col, color="#63C1FF")
    #plt.title("Count of "+ col)
    #plt.grid(axis="both", linestyle="-", alpha=0.7)
    #plt.show()

#OUTLIERS:-  

#for col in num_cols:
    #sns.boxplot(x=df[col], color="#552105")
    #plt.title("Box plot of" +col)


for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3-Q1

    lower = Q1-1.5*IQR
    upper = Q3+1.5*IQR

    outliers = df[(df[col]<lower) | (df[col]>upper)]
    print(col, "->lower limits:", round(lower,2),"| upper limits:", round(upper,2), "|outliers",len(outliers))

# Target disribution

print (df["G3"].value_counts())
print()
print((df["G3"].value_counts(normalize=True)*100).round(1))


# BAR chart of G3
#sns.countplot(data=df, x="G3", palette="mako")
#plt.title("Final Grade Distribution")
#plt.show()

#df.groupby("G3")[num_cols].mean()

#for col in num_cols:
    #sns.boxplot(data=df, x="G3", y=col,hue="G3", palette="mako", legend=False)
    #plt.title(col+"G3")
    #plt.show()

#for col in categorical_columns:
    #sns.countplot(data=df, x=col,hue="G3", palette="rocket", legend=False)
    #plt.title(col+" vs G3")
    #plt.show()

#s#ns.scatterplot(data=df, x="G1", y="G3")
#plt.show()

#s#ns.scatterplot(data=df, x="G2", y="G3")
#plt.show()

#sns.scatterplot(data=df, x="absences", y="G3")
#plt.show()

#sns.scatterplot(data=df,x="health", y="G3" )
#plt.show()

#s#ns.scatterplot(data=df, x="Dalc", y="G3")
#plt.show()

#sns.scatterplot(data=df, x="Walc", y="G3")
#plt.show()


##Datacleaning
rows_before = len(df)
df = df.dropna().reset_index(drop=True)
print("Rows before:", rows_before)
print("Rows after removing missing value:", len(df))
print("no. of rows removed", rows_before-len(df))

rows_before =len(df)
df= df.drop_duplicates().reset_index(drop=True)

print("Rows before:", rows_before)
print("Rows after removing duplicates:", len(df))
print("no. of rows removed", rows_before-len(df))


#outliers
#outliers

rows_before = len(df)

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3-Q1

    lower = Q1-1.5*IQR
    upper = Q3+1.5*IQR

    outside = df[(df[col]>= lower) & (df[col]<=upper)]
    print(col,"outliers:", outside.sum())

df= df.reset_index(drop=True)

print("Rows before:", rows_before)
print("Rows after outliers:", len(df))
print("no. of rows removed", rows_before-len(df))


for col in num_cols:
    #sns.boxplot(x=df[col], color="orange")
   # plt.title("box plot of" + col +"(after removing outliers)")
    #plt.show()


    df = df.rename(columns={
    "Pstatus": "p_status",
    "Medu": "m_edu",
    "Fedu": "f_edu",
    "Mjob": "m_job",
    "Fjob": "f_job",
    "schoolsup": "school_sup",
    "famsup": "fam_sup",
    "famrel": "fam_rel",
    "freetime": "free_time"
})

#print("updated cols name:", list(df.columns))
#df.head()


# Datapreprocessing

df_pre = df.copy()
df_pre = df_pre.drop(columns=["sex","age","romantic"])
print("columns left after droping", list(df_pre.columns))

df_pre["school_sup"] = df_pre["school_sup"].map({"yes": 1, "no": 0})

df_pre["fam_sup"] = df_pre["fam_sup"].map({"yes": 1, "no": 0})

df_pre["paid"] = df_pre["paid"].map({"yes": 1, "no": 0})

df_pre["activities"] = df_pre["activities"].map({"yes": 1, "no": 0})

df_pre["nursery"] = df_pre["nursery"].map({"yes": 1, "no": 0})

df_pre["higher"] = df_pre["higher"].map({"yes": 1, "no": 0})

df_pre["internet"] = df_pre["internet"].map({"yes": 1, "no": 0})

df_pre[["school_sup","fam_sup","paid","activities","nursery","higher","internet"]].head()


one_hot_encoding = [
    "school", "address", "famsize", "p_status",
    "m_job", "f_job", "reason", "guardian"
]

df_pre = pd.get_dummies(
    df_pre,
    columns=one_hot_encoding,
    drop_first=True,
    dtype=int
)
print(df_pre.head())


from sklearn.preprocessing import StandardScaler

scale_cols = [
        "absences", "G1", "G2","studytime","traveltime"
]

print("before scaling")
print(df_pre[scale_cols].describe().round(2))


scaler = StandardScaler()

df_pre[scale_cols]= scaler.fit_transform(df_pre[scale_cols])

print("after scaling")

print(df_pre[scale_cols].describe().round(2))



print("shape:", df_pre.shape)
print("missing values:", df_pre.isnull().sum().sum())
print()
df_pre.info()

                   #### MODEL TRAINING ####

#Data Sepration

y = df_pre["G3"]
X = df_pre.drop("G3", axis=1)

print("X Shape:", X.shape)
print("y Shape:", y.shape)


#Data splitting

from sklearn.model_selection import train_test_split

X_train,X_test,y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=100)

print(X_train)
print(X_test)

# Model Building


# Linear Regression (training the model)

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train,y_train)


# Applying the model to make a prediction

y_lr_train_pred = lr.predict(X_train)
y_lr_test_pred = lr.predict(X_test)
print(y_lr_train_pred)
print(y_lr_test_pred)


#  Evaluate model performance

from sklearn.metrics import mean_squared_error, r2_score

lr_train_mse = mean_squared_error(y_train, y_lr_train_pred)
lr_train_r2 = r2_score(y_train, y_lr_train_pred)

lr_test_mse = mean_squared_error(y_test, y_lr_test_pred)
lr_test_r2 = r2_score(y_test, y_lr_test_pred)

print('LR MSE (Train):', lr_train_mse)
print('LR R2 (Train):', lr_train_r2)
print('LR MSE (Test):', lr_test_mse)
print('LR MSE (Test):', lr_test_r2)

lr_results = pd.DataFrame(['Linear regression', lr_train_mse, lr_train_r2, lr_test_mse, lr_test_r2]).transpose()
lr_results.columns = ['Method','Training MSE','Training R2','Testing MSE','Testing R2']
print(lr_results)



#RANDOM FOREST (training the model)

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor()
rf.fit(X_train,y_train)


# Applying the model to make a prediction

y_rf_train_pred = rf.predict(X_train)
y_rf_test_pred = rf.predict(X_test)


#  Evaluate model performance

from sklearn.metrics import mean_squared_error, r2_score

rf_train_mse = mean_squared_error(y_train, y_rf_train_pred)
rf_train_r2 = r2_score(y_train, y_rf_train_pred)

rf_test_mse = mean_squared_error(y_test, y_rf_test_pred)
rf_test_r2 = r2_score(y_test, y_rf_test_pred)

print('RF MSE (Train):', rf_train_mse)
print('RF R2 (Train):', rf_train_r2)
print('RF MSE (Test):', rf_test_mse)
print('RF MSE (Test):', rf_test_r2)

rf_results = pd.DataFrame(['Random Forest', rf_train_mse, rf_train_r2, rf_test_mse, rf_test_r2]).transpose()
rf_results.columns = ['Method','Training MSE','Training R2','Testing MSE','Testing R2']
print(rf_results)
# DECISION TREE (training the model)

from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)


# Applying the model to make a prediction

y_dt_train_pred = dt.predict(X_train)
y_dt_test_pred = dt.predict(X_test)


# Evaluate model performance

dt_train_mse = mean_squared_error(y_train, y_dt_train_pred)
dt_train_r2 = r2_score(y_train, y_dt_train_pred)

dt_test_mse = mean_squared_error(y_test, y_dt_test_pred)
dt_test_r2 = r2_score(y_test, y_dt_test_pred)

print('DT MSE (Train):', dt_train_mse)
print('DT R2 (Train):', dt_train_r2)
print('DT MSE (Test):', dt_test_mse)
print('DT R2 (Test):', dt_test_r2)


# Results

dt_results = pd.DataFrame(
    ['Decision Tree', dt_train_mse, dt_train_r2, dt_test_mse, dt_test_r2]
).transpose()

dt_results.columns = [
    'Method', 'Training MSE', 'Training R2',
    'Testing MSE', 'Testing R2'
]

print(dt_results)


# Model Comparison

df_models = pd.concat([lr_results,rf_results,dt_results], axis=0)
print(df_models)
df_models.reset_index(drop=True)


# Data Visulization

import matplotlib.pyplot as plt

plt.scatter(x=y_train, y=y_lr_train_pred, c='green', alpha=0.3)
z= np.polyfit(y_train, y_lr_train_pred,1)
p = np.poly1d(z)

plt.plot(y_train, p(y_train),'red')
plt.ylabel('Predict Grades(G3)')
plt.xlabel('Actual Grades')


 # Data Visulization

import matplotlib.pyplot as plt

plt.scatter(x=y_train, y=y_dt_train_pred, c='green', alpha=0.3)
z= np.polyfit(y_train, y_dt_train_pred,1)
p = np.poly1d(z)

plt.plot(y_train, p(y_train),'red')
plt.ylabel('Predict Grades(G3)')
plt.xlabel('Actual Grades')

import pickle
model = dt
with open('model_pickle','wb') as file:
    pickle.dump(model,file)

with open('model_pickle','rb') as f:
    mp = pickle.load(f)
predictions = mp.predict(X_test)

predictions = mp.predict(X_test)

print(predictions[:10])