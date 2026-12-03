"""
The code used in order to plot all the data
"""
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import linalg
import numpy as np
from matplotlib.patches import Ellipse
import adjustText # Overlapping annotation in plots MCA



main_color = "#e3000b" # Radboud colors 
def corr_cluster(df):
    """
    Plot correlation and clustermap
    """
    # Sub plots
    # fig, ax =plt.subplots(1,2)

    # Correlation
    corr = df.corr(numeric_only=True)
    fig,ax = plt.subplots(figsize=(12,10))
    sns.heatmap(corr,annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5,ax=ax)
    ax.set_title("Correlation matrix")
    plt.show()

    # Cluster map 
    # sns.clustermap(df)
    # plt.title("Cluster map")
    # plt.show()
    return None

def plot_gmm_components(results):
    fig,ax = plt.subplots(nrows=1,ncols=2,figsize=(12,4),sharex=True)

    bic,aic = results
    sns.barplot(
    data=bic,
    
    x="Number of components",
    y="BIC score",
    hue="Type of covariance",
    ax=ax[0]
    )
    ax[0].set_ylabel("Cross-validated BIC")

    sns.barplot(
    data=aic,
    
    x="Number of components",
    y="AIC score",
    hue="Type of covariance",
    ax=ax[1]
    )
    ax[1].set_ylabel("Cross-validated AIC")

    return fig,ax

def plot_lca_components(results):
    fig,ax = plt.subplots(nrows=1,ncols=2,figsize=(12,4),sharex=True)

    bic,aic = results
    sns.barplot(
    data=bic,
    
    x="Number of components",
    y="BIC score",
    color=main_color,
    ax=ax[0]
    )
    ax[0].set_ylabel("Cross-validated BIC")
    ax[0].set_xlabel("Number of classes")

    sns.barplot(
    data=aic,
    
    x="Number of components",
    y="AIC score",
    color=main_color,
    ax=ax[1]
    )
    ax[1].set_ylabel("Cross-validated AIC")
    ax[1].set_xlabel("Number of classes")

    return fig,ax



def plot_gmm(chosen_model,X_train,X_test):
        """
        
        """
        # chosen_component = 3
        # chosen_model = models[chosen_component - 1]
    
        colors = ['blue','green','red',"purple","grey"]

        cov_type = chosen_model.covariance_type

        #Labels
        labels_train = chosen_model.predict(X_train)
        labels_test = chosen_model.predict(X_test)
             
        fig,ax = plt.subplots()

        ax.scatter(X_train.iloc[:,0],X_train.iloc[:,1],label='train',c=[colors[i] for i in labels_train])
        ax.scatter(X_test.iloc[:,0],X_test.iloc[:,1],label='test',c=[colors[i] for i in labels_test],marker='x')
    
        for n in range(chosen_model.n_components):
            mean = chosen_model.means_[n,:2]
            if cov_type =='spherical':
                covariance = np.eye(2) * chosen_model.covariances_[n]
                
                v,w = linalg.eigh(covariance)
                
                angle = np.arctan2(w[0][1],w[0][0])
                angle = 180.0 * angle / np.pi
                v = 2.0 * np.sqrt(2.0) * np.sqrt(v)
                # covariance = 
                ellipse = Ellipse(mean,v[0],v[1],angle = 180.0 + angle,color=colors[n])
                ellipse.set_clip_box(fig.bbox)
                ellipse.set_alpha(0.5)
                ax.add_patch(ellipse)
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.legend()
            
        plt.axis('equal')
        # fig.show()
        return fig,ax


def plot_mca(mca,X,color):
    
    
    
    """
    input:
    mca : MCA model
    X : data model was fitted on
    color: color
    
    output:
    fig,ax 
    """
    labels = {
    '43.E': 'Lectures (in person)',
    '43.F': 'Lectures (from home)',
    '43.A': 'Slides', 
    '43.B': 'Extra exercises',
    '43.C': 'Books',
    '43.D': 'Lovelace', 
    '43.G': 'Practice sessions',
    '43.H': 'Summaries',
    '43.I': 'Peers', 
    '43.J': 'Feedback',
    '44': 'Practice att.', 
    '45': 'Lecture att.'
    }
    # Coordinates
    cords = mca.column_coordinates(X)

    #Keep columns that do not end in '0' (not used strategy)
    keep = [index[-1] != '0' for index in cords.index]
    cords = cords[keep]

    
    # Percentage of inertia per dimension (corrected)
    percentage = mca.percentage_of_variance_
    
    # plotting
    fig,ax = plt.subplots(figsize=(7,5))
    ax.scatter(cords[0],cords[1],color=color)
    ax.set_xlabel(f"Dimension 1 ({percentage[0]:.2f}%)")
    ax.set_ylabel(f"Dimension 2 ({percentage[1]:.2f}%)")

    # Lines from origin
    ax.axhline(0,color='grey',alpha=0.5)
    ax.axvline(0,color='grey',alpha=0.5)

    # Annotation for the points
    annotations = []
    for index in cords.index:
        question,answer = index.split("__") # Split on __ question = 43.x, answer= 1

        # cords for both dimensions
        x= cords.loc[index,0]
        y= cords.loc[index,1]

        # if strategy question
        # print(question[:2])
        if question[:2] == '43':
            label = labels[question]
        else: # attendance (shows answer)
            label = f"{labels[question]} {answer}"


        # ax.annotate(label,(x,y),fontsize=7,xytext=(3,3),textcoords='offset points')
        annotations.append(ax.text(x,y,label,fontsize=7))
    adjustText.adjust_text(annotations,ax=ax, arrowprops=dict(arrowstyle="->", color='r', lw=0.5))
        
    # print(cords)
    
    
    return fig,ax