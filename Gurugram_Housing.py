import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import cross_val_score



# 1. Load the dataset
housing = pd.read_csv("Gurugram_Housing_Data.csv")

# 2. Create a Stratified Test Set
housing['income_cat'] = pd.cut(housing["median_income"],
                               bins = [0.0, 1.5, 3.0, 4.5, 6.0,np.inf],
                               labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits=1,test_size = 0.2,random_state=42)

for train_index,test_index in split.split(housing,housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat',axis = 1)
    strat_test_set = housing.loc[test_index].drop('income_cat',axis = 1)
    
    
# Working on training Set 
housing = strat_train_set.copy()

# 3. Seperate predictors and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value",axis = 1)

#4. Seperate numerical and Categorical Columns
num_attribs = housing.drop("ocean_proximity",axis = 1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. Creating Pipeline
# Numerical Pipeline
num_pipeline = Pipeline([
    ('imputer',SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical Pipeline
cat_pipeline = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

# Full Pipeline
full_pipline = ColumnTransformer([
    ("num",num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs),
])

# 6. transform the data
housing_prepared = full_pipline.fit_transform(housing)

# housing_prepared is now a NumPy array ready for training
# print(housing_prepared.shape)

#7. Train the model
# Liner Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
# lin_rmse = root_mean_squared_error(housing_labels,lin_preds)
# print(f"The Root Mean Squared Error For Liner Regression is : {lin_rmse}")
lin_rmse = -cross_val_score(lin_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error" , cv = 10)

print(pd.Series(lin_rmse).describe())




# Decison Tree
Dec_reg = DecisionTreeRegressor()
Dec_reg.fit(housing_prepared,housing_labels)
Dec_preds = Dec_reg.predict(housing_prepared)
# Dec_rmses = root_mean_squared_error(housing_labels,Dec_preds)
Dec_rmses = -cross_val_score(Dec_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error" , cv = 10)
# print(f"The Root Mean Squared Error For Decision Tree Regression is : {Dec_rmses}")
print(pd.Series(Dec_rmses).describe())


# Random Forest Tree
Rand_Tree_reg = RandomForestRegressor()
Rand_Tree_reg.fit(housing_prepared,housing_labels)
Rand_Tree_preds = Rand_Tree_reg.predict(housing_prepared)
# Rand_Tree_rmse = root_mean_squared_error(housing_labels,Rand_Tree_preds)
# print(f"The Root Mean Squared Error For Random Forest Regression is : {Rand_Tree_rmse}")
Rand_Tree_rmse = -cross_val_score(Rand_Tree_reg,housing_prepared,housing_labels,scoring = "neg_root_mean_squared_error" , cv = 10)

print(pd.Series(Rand_Tree_rmse).describe())

