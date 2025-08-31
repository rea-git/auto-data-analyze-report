from flask import Flask, request, redirect, url_for,render_template, send_file
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder
from scipy.stats.mstats import winsorize
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, r2_score
import os
import seaborn as sns
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
app = Flask(__name__)

@app.route('/',methods = ['POST','GET'])
def index():
    if request.method == 'GET':
        return render_template('index.html')
    else:
        data = pd.read_csv(request.files['data'])
        missing_method = request.form.get('missing_method')
        outlier_method = request.form.get('outlier_method')
        #cleaning
        def to_numeric(data):
            for col in data.columns:
                numeric_count = pd.to_numeric(data[col], errors='coerce').notna().sum()
                total_count = len(data[col])

                # If majority are numbers, convert whole column to numeric
                if numeric_count / total_count > 0.8:  # threshold can be tuned
                    # Replace non-numeric (like 'Nil') with 0 before converting
                    data[col] = pd.to_numeric(data[col], errors='coerce').fillna(np.nan)
                    # Step 2: Label encode only remaining object columns
            return data
        def encoding(data):
            encoder_mapping = {}
            for col in data.select_dtypes(include=['object']).columns:
                encoder = LabelEncoder()
                data[col] = encoder.fit_transform(data[col])
                encoder_mapping[col] = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))
            return data, encoder_mapping
        def missing_value(data,method):
            if method == 'mean':
                data = data.fillna(data.mean())
            if method == 'median':
                data = data.fillna(data.median())
            if method == 'mode':
                data = data.fillna(data.mode().iloc[0])
            if method == 'KNN':
                numeric_cols = data.select_dtypes(include=['number']).columns
                imputer = KNNImputer(n_neighbors=2)
                imputed_array = imputer.fit_transform(data[numeric_cols])
                imputed_df = pd.DataFrame(imputed_array, columns=numeric_cols, index=data.index)
                data[numeric_cols] = imputed_df  # assign back safely
            if method == 'remove':
                data = data.dropna() # remove empty 
            return data
        def outlier(data,method):
            if method =='winsorize':
                for col in data.select_dtypes(include=['number']).columns:
                    data[col] =winsorize(data[col], limits=[0.05, 0.05])
            return data
        new_data = data.copy()
        new_data = to_numeric(new_data)
        new_data,encoder_mapping = encoding(new_data)

        new_data = new_data.dropna(axis=1, how='all')
        new_data = new_data.loc[:, ~new_data.columns.str.contains('^Unnamed')]

        new_data = missing_value(new_data,missing_method)
        new_data = outlier(new_data,outlier_method)
        data_descrip = data.describe()
        new_data_descrip = new_data.describe()

        new_data_columns = new_data.columns.tolist()

        new_data.to_csv('static/outputcsv.csv', index=False)

        new_data.to_excel('static/outputexcel.xlsx', index=False)
        # Table headers
        html_output = "<table border='1'><tr><th>Column</th><th>Category</th><th>Encoded</th></tr>"
        
        # Loop through columns and their mappings
        for col, mapping in encoder_mapping.items():
            for category, code in mapping.items():
                html_output += f"<tr><td>{col}</td><td>{category}</td><td>{code}</td></tr>"
        #margin of error
        z_scores = {
            '90%':1.645,
            '95%':1.96,
            '99%':2.575
        }
        n= new_data_descrip.loc['count']
        std = new_data_descrip.loc['std']
        margin_errors = {}
        for level, z in z_scores.items():
            margin_errors[level] = z * (std / np.sqrt(n))
        margin_errors_df = pd.DataFrame(margin_errors)

        html_output += "</table>"
        numeric_data = new_data.select_dtypes(include=['number'])
        corr = numeric_data.corr()

        plt.figure(figsize=(20,16))
        plt.tight_layout() 
        sns.heatmap(corr, annot=True, cmap='coolwarm')
        plt.savefig('static/images/corr.png', bbox_inches='tight')
        plt.close()
    return render_template('output.html',new_data_columns = new_data_columns, margin_of_error = margin_errors_df.to_html(), encoding_mapping = html_output,missing_method = missing_method,outlier_method = outlier_method,bef_html = data_descrip.to_html(), aft_html = new_data_descrip.to_html())
@app.route('/process', methods=['POST','GET'])
def process():
    new_data=pd.read_csv('static/outputcsv.csv')
    try:
        # Get user selections
        x_cols = request.form.getlist('x_cols')
        y_col = request.form.get('y_cols')
        model_choice = request.form.get('model')
        graph = request.form['graph']

        # Remove Y from X if selected accidentally
        if y_col in x_cols:
            x_cols.remove(y_col)

        # Prepare data
        X = new_data[x_cols]
        y = new_data[y_col]

        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Validate target type
        is_classification = model_choice in ['logistic_regression', 'random_forest', 'svm']
        if is_classification and y.dtype.kind in ['i', 'f']:  # Numeric Y
            # Check if Y is actually continuous (more than 10 unique values = likely regression)
            if len(y.unique()) > 10:
                return "Error: Selected a classification model but Y seems continuous. Please choose a regression model."
        if not is_classification and y.dtype.kind not in ['i', 'f']:
            return "Error: Selected a regression model but Y is not numeric."

        # Initialize model
        if model_choice == 'linear_regression':
            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = r2_score(y_test, y_pred)
            result = f"Linear Regression R² Score: {score:.4f}"

        elif model_choice == 'logistic_regression':
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            result = f"Logistic Regression Accuracy: {score:.4f}"

        elif model_choice == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            result = f"Random Forest Accuracy: {score:.4f}"

        elif model_choice == 'svm':
            model = SVC()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            result = f"SVM Accuracy: {score:.4f}"

        else:
            result = "Invalid model choice."

        return render_template('result.html', result = result)

    except ValueError as ve:
        return f"ValueError: {ve}"
    except Exception as e:
        return f"Error: {e}"
@app.route('/generate_graph', methods = ['POST','GET'])
def generate_graph():
    new_data=pd.read_csv('static/outputcsv.csv')
    x_col = request.form.get('graph_x_cols')
    y_col = request.form.get('graph_y_cols')
    graph_type = request.form.get('graph_type')

    # Validate columns
    if x_col not in new_data.columns or y_col not in new_data.columns:
        return "Invalid column selection"

    # Path for saving graph
    graph_path = os.path.join('static', 'images', 'generated_graph.png')

    # Create graph
    plt.figure(figsize=(8, 6))
    
    try:
        if graph_type == 'line':
            plt.plot(new_data[x_col], new_data[y_col], marker='o')
        elif graph_type == 'bar':
            plt.bar(new_data[x_col], new_data[y_col])
        elif graph_type == 'scatter':
            plt.scatter(new_data[x_col], new_data[y_col])
        elif graph_type == 'histogram':
            plt.hist(new_data[x_col], bins=10, alpha=0.7, label=x_col)
            plt.hist(new_data[y_col], bins=10, alpha=0.7, label=y_col)
            plt.legend()
        elif graph_type == 'pie':
            # For pie chart, only one column makes sense, so we'll use y_col
            data_counts = new_data[y_col].value_counts()
            plt.pie(data_counts, labels=data_counts.index, autopct='%1.1f%%')
        else:
            return "Unsupported graph type selected"
    except Exception as e:
        return f"Error generating graph: {e}"

    # Labels and title
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"{graph_type.capitalize()} Chart of {y_col} vs {x_col}")

    # Save and close
    plt.tight_layout()
    plt.savefig(graph_path)
    plt.close()

    return render_template('result.html', graph_img=graph_path)

app.run(debug=True)