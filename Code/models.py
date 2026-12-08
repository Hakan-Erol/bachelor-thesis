"""
The code used in order to develop the models
"""
import prince
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy import linalg
import numpy as np
from matplotlib.patches import Ellipse
import stepmix
from stepmix.stepmix import StepMix
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,mean_squared_error,r2_score
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import pandas as pd

def MCA(X_train,X_test):
    """
    input:
    X_train : Train set 
    X_test: Test set

    output:

    mca : MCA model
    X_train_cor: Train set (row coordinates)
    X_test_cor: test set (row coordinates)
    (X_train,X_test): both sets without row coordinates
    """
    answers_43 = ["A","B","C","D","E","F","G","H","I","J"]
    cols_mca = [f"43.{i}" for i in answers_43] + ['44','45']
    """
    We will fit the MCA on question 43 (Learning strategies) and on
    practice and lecture attendance
    """

    X_train_mca =  X_train[cols_mca]
    X_test_mca =  X_test[cols_mca]
    # For this package
    # MCA model
    mca = prince.MCA(
    n_components=12,
    engine='sklearn',
    random_state=42,
    correction="greenacre", # (Abdi and Valentin, 2007).
    one_hot=True, 
    check_input=True,
    copy=True)

    # Fitting model on trainset
    mca = mca.fit(X_train_mca)

    # Taking row coordinates
    X_train_cor = mca.row_coordinates(X_train_mca)
    X_test_cor = mca.row_coordinates(X_test_mca)

    # Eigenvalue Summary
    print(mca.eigenvalues_summary)

    

    return mca,X_train_cor,X_test_cor,(X_train,X_test),cols_mca


# Function from sklearn https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html#sphx-glr-auto-examples-mixture-plot-gmm-selection-py
def gmm_bic_score(estimator, X):
    """Callable to pass to GridSearchCV that will use the BIC score."""
    # Make it negative since GridSearchCV expects a score to maximize
    return -estimator.bic(X)

def gmm_aic_score(estimator, X):
    """Callable to pass to GridSearchCV that will use the BIC score."""
    # Make it negative since GridSearchCV expects a score to maximize
    return -estimator.aic(X)


def GMM(X_train,X_test):
    """
    input:
    X_train : Train set 
    X_test: Test set

    output:

    models : Gaussian mixture models
    
    """

    # source https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html#sphx-glr-auto-examples-mixture-plot-gmm-selection-py
    grid_searches = []
    results = []
    for score_func,name in [(gmm_bic_score,"BIC score"),(gmm_aic_score,"AIC score")]:
        param_grid = {
        "n_components": range(1, 7),
        "covariance_type": ["spherical", "tied", "diag", "full"],
        }
        grid_search = GridSearchCV(
            GaussianMixture(random_state=42,n_init=20), param_grid=param_grid, scoring=score_func,cv=5
        )
        grid_search.fit(X_train)




        df = pd.DataFrame(grid_search.cv_results_)[
        ["param_n_components", "param_covariance_type", "mean_test_score"]
        ]
        df["mean_test_score"] = -df["mean_test_score"]
        df = df.rename(
            columns={
                "param_n_components": "Number of components",
                "param_covariance_type": "Type of covariance",
                "mean_test_score": name,
            }
        )
        print(grid_search.best_params_)
        grid_searches.append(grid_search)
        results.append(df)
    return grid_searches,results

    # # Testing different models using the BIC (choose lowest)
    # components = range(1,7) # 7 different components

    # models = [] # List of fitted models
    # for cov in ['full', 'tied', 'diag', 'spherical']:
    #     for n in components:
    #         gm = GaussianMixture(n_components=n,random_state=42,n_init=20,covariance_type=cov).fit(X_train)
    #         print(f'{cov}: components:{n}\n\tBIC:{gm.bic(X_train):.2f}\n\tAIC:{gm.aic(X_train):.2f}')
    #         models.append(gm)

    # return models


def lca_bic_score(estimator, X):
    """Callable to pass to GridSearchCV that will use the BIC score."""
    # Make it negative since GridSearchCV expects a score to maximize
    return -estimator.bic(X)

def lca_aic_score(estimator, X):
    """Callable to pass to GridSearchCV that will use the BIC score."""
    # Make it negative since GridSearchCV expects a score to maximize
    return -estimator.aic(X)
def LCA(X_train):
    """
    input:
    X_train : Train set 
    X_test: Test set

    output:

    models : LCA models
    
    """
    grid_searches = []
    results = []

    for score_func,name in [(lca_bic_score,"BIC score"),(lca_aic_score,"AIC score")]:

        param_grid = {
        "n_components": range(1, 7),}

        grid_search = GridSearchCV(
            StepMix(measurement="categorical",random_state=42,n_init=20,verbose=0,progress_bar=0), param_grid=param_grid, scoring=score_func,cv=5
        )
        grid_search.fit(X_train)




        df = pd.DataFrame(grid_search.cv_results_)[
        ["param_n_components", "mean_test_score"]
        ]
        df["mean_test_score"] = -df["mean_test_score"]
        df = df.rename(
            columns={
                "param_n_components": "Number of components",
                "mean_test_score": name,
            }
        )
        print(grid_search.best_params_)
        grid_searches.append(grid_search)
        results.append(df)
    return grid_searches,results

    # components = range(1,7)

    # models = [] # List of fitted models
    # for n in components:
    #     model = StepMix(n_components=n, measurement="categorical",random_state=42,n_init=20).fit(X_train)
    #     print(f'components:{n}\n\tBIC:{model.bic(X_train):.2f}\n\tAIC:{model.aic(X_train):.2f}')
    #     models.append(model)
    # return models

def LCA_blrt(X_train):
    """
    Run BLRT test for a range of 4 of classes
    """
    model = StepMix(measurement="categorical",random_state=42,n_init=20,verbose=0,progress_bar=0)

    p_vals = stepmix.bootstrap.blrt_sweep(model, X_train, Y=None, low=1, high=4, n_repetitions=100, random_state=42)
    return p_vals

def XGBoost(X_train,X_test,y_train,y_test):

    # Parameters
    parameters = {
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [2, 3, 4],
                'min_child_weight': [1,5,10],
                'n_estimators': [1,5,25,50,100,250]
    }

    # 5 fold cross-validation
    xgb_grid = GridSearchCV(
        xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
        parameters,
        cv = 5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )

    # Start
    xgb_grid.fit(X_train,y_train)

    # Print score squarred error + parameters
    print(-xgb_grid.best_score_)
    print(xgb_grid.best_params_)

    # Pick best estimator
    bst = xgb_grid.best_estimator_
    return bst

def eval_model(model,X_test,y_test):
    # Evaluate best estimator on test set
    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test,y_pred)
    mse= mean_squared_error(y_test,y_pred)
    r2 = r2_score(y_test,y_pred)

    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R2 score: {r2:.2f}")
    return

def baseline_test(X_train,X_test,y_train,y_test):


    # Impute NaN values in Q47
    median47 = X_train['47'].median()
    X_train['47'] = X_train['47'].fillna(median47)
    X_test['47'] = X_test['47'].fillna(median47)

    # Fit Linear Regression model on training data
    lr = LinearRegression().fit(X_train,y_train)

    # Evaluate model
    eval_model(lr,X_test,y_test)
    return lr