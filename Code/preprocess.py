"""
The code used in order to preprocess all the data
"""
import pandas as pd
import pickle
def remove_no_consent(df,col,remove_nan):
    """
    input:
    df : Pandas dataframe 
    col: The consent column of the df 
    remove_nan: Removing NaN values or not

    output:

    df : Pandas dataframe with only questioners who gave consent and possibly no NaN values.

    """
    # Copy original data frame to compare to new one
    df_before = df.copy()

    # Keep people who gave consents (A)
    df = df[col=='A']

    if remove_nan:
        df = df.dropna(subset=['43','44','45','46'])

    print("Shape:",df.shape)
    print("Number of people who gave consent:",df.shape[0])
    print(f"Difference with total: {df_before.shape[0] - df.shape[0]}, Percentage: {((df.shape[0] / df_before.shape[0]) *100):.2f}%")

    return df

def translate(df):
    """
    Input:
    df : Pandas Dataframe
    
    Output:

    df: Translate the columns in the right manner for one hot encoding + normalization
    """
    # Question 44 and 45 will be translated to numerical values
    df["44"] = df["44"].replace(["A","B","C","D","E"],[1,2,3,4,5])
    df["45"] = df["45"].replace(["A","B","C","D","E"],[1,2,3,4,5])
    df["41"] = df["41"].replace(["A","B","C","D","E"],[1,2,3,4,5])
    # Question 43 needs to be represented as 10 distinct columns to indicate if strategy was present (0=no 1=yes)
    

    answers_43 = ["A","B","C","D","E","F","G","H","I","J"]

    
    for answer in answers_43:
        
        # Ones if the choice (A - J) is present in the answer
        ones = [1  if isinstance(x,str) and answer in x else 0 for x in df["43"]] # Some people did not fill this one in -> NaN value 
        df[f"43.{answer}"] = ones

    # print("Before",df.head())

    # Drop old column
    df = df.drop('43', axis=1)
    # Re order columns
    cols = df.columns.tolist()
    
    cols = cols[7:] + [cols[0]] + cols[2:7]  # first columns 43.answer + exclude consent column

    df = df[cols]

    df_unnorm = df.copy()
    # column 44 and 45 need normalization (values between 0 and 1 instead of 1 till 5).
    def normalize_0_1(col):
        return (col-1)/4
    df['44'] = normalize_0_1(df['44'])
    df['45'] = normalize_0_1(df['45'])
    # print("\nafter\n",df.head())
    return df,df_unnorm

def prepare_XGBoost(X_train,X_test,mca,chosen_model):
    """
    Input:

    X_train: Train data raw
    X_test: Test data raw
    mca: MCA model 
    chosen_model: GMM model 

    Output:
    Train and test with new cluster probability columns

    target variable y as seperate data 
    """
    # Remove Q40 (which cohort)
    X_train = X_train.drop(columns=['40'])
    X_test = X_test.drop(columns=['40'])

    # Remove implausible hours per week with mask
    mask_train = X_train["46"]<20
    mask_test = X_test["46"]<20

    X_train = X_train[mask_train]
    X_test = X_test[mask_test]

    # Make target variables
    y_train = X_train['points'].copy()
    y_test = X_test['points'].copy()

    # Remove target variables from original table
    X_train = X_train.drop(columns='points')
    X_test = X_test.drop(columns='points')

    # Mask for first 3 dimensions of the MCA
    dim_mask = mca.row_coordinates(X_train).columns[:3]
    dim_mask2 = mca.row_coordinates(X_test).columns[:3]

    # Cluster probabilities
    cluster_probabilities_train = chosen_model.predict_proba(mca.row_coordinates(X_train)[dim_mask])
    cluster_probabilities_test = chosen_model.predict_proba(mca.row_coordinates(X_test)[dim_mask2])

    # Add cluster probabilities as columns for train and test set
    X_train["proba_1"]=cluster_probabilities_train[:,0]
    X_train["proba_2"]=cluster_probabilities_train[:,1]

    X_test["proba_1"]=cluster_probabilities_test[:,0]
    X_test["proba_2"]=cluster_probabilities_test[:,1]


    return X_train,X_test,y_train,y_test


def load_saved():
    """
    Function for the recommendation notebook that loads the saved data and models
    
    output: 

    X_train,X_test,y_train,y_test
    mca: MCA model
    gmm: GMM 
    """

    X_train = pd.read_csv("Results/X_train",index_col=0 )
    X_test = pd.read_csv("Results/X_test",index_col=0 )

    # Make target variables
    y_train = X_train['points'].copy()
    y_test = X_test['points'].copy()

    # Remove target variables from original table
    X_train = X_train.drop(columns='points')
    X_test = X_test.drop(columns='points')


    # load GMM
    with open('Results/GMM.pkl','rb') as f:
        gmm = pickle.load(f)
        
    # load MCA
    with open('Results/MCA.pkl','rb') as f:
        mca = pickle.load(f)
    return X_train,X_test,y_train,y_test,mca,gmm

def prepare_rec (X_train,X_test,mca):
    """
    Preparing and adding columns for the recommendations
    incl clusters & first three dimensions (MCA)
    """

    answers_43 = ["A","B","C","D","E","F","G","H","I","J"]
    cols_mca = [f"43.{i}" for i in answers_43] + ['44','45']

    # Assign cluster (highest prob)
    X_train['cluster'] = X_train[['proba_1','proba_2']].values.argmax(axis=1)
    X_test['cluster'] = X_test[['proba_1','proba_2']].values.argmax(axis=1)

    # Take first 3 dimensions (for kNN)
    X_train[['dim1','dim2','dim3']] = mca.row_coordinates(X_train[cols_mca]).iloc[:,:3].values
    X_test[['dim1','dim2','dim3']] = mca.row_coordinates(X_test[cols_mca]).iloc[:,:3].values




    return X_train,X_test
