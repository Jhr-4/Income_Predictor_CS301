from dash import dash, dcc, html, Input, Output, State
import pandas as pd
import plotly.express as px

import base64
import io

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

#"Use scikit-learn’s Pipeline module, applying one-hot encoding for categorical variables and handling missing values automatically"
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

app = dash.Dash(__name__)

df = None #populated once user uploads a csv file
pipeline = None #populated once user trains the model

app.layout = html.Div(
    children=[
        dcc.Upload(id='file_upload_comp',
            children=[html.Button('Upload File',style={'width': '100%', 'height': '100%', 'background-color':'lightgray'})],
            style={'width': '100%', 'height': '3em'}
        ),

        html.Div(
            children=[
            html.P("Select Target:", style={'margin':"1em"}),
            dcc.Dropdown(
                id='select_target',
                style={'width': '250px'},
                options=[],
            )
            ],
            style={'display': 'flex', 'margin':'auto', 'alignItems': 'center', 'justify-content': 'center', 'height':'3em', 'background-color':'lightgray', 'margin-top': '.25em'}
        ),

        html.Div(
            id='graphs',
            children=[
                html.Div(
                    children=[
                        dcc.RadioItems(id="graph1_radio", options={}, inline=True),
                        dcc.Graph(id='graph_comp1'),
                    ],
                    style={"width": "50%"}
                ),
                html.Div(
                    children=[
                        dcc.RadioItems(id="graph2_radio", options={}, inline=True),
                        dcc.Graph(id='graph_comp2'),
                    ],
                    style={"width": "50%"}
                ),
            ],
            style={
                "display": "flex",
            }
        ),


        html.Div(
            id='train_comp',
            children=[
                dcc.Checklist(
                    id='train_checklist',
                    options=[],
                    inline=True
                ),

                html.Button('Train', id='train_button', style={'width': '10em', 'height': '100%', 'background-color':'lightgray', 'padding':'1em'})
            ],
            style={'display': 'flex', 'flex-direction':'column', 'alignItems': 'center', 'justify-content': 'center', 'width':'95%', 'margin':'auto', 'border':'2px solid lightgray', 'margin-top':'1em', 'padding':'1em'}


        ),

        html.Div(
            id='pred_comp',

            children=[

                html.P("The Accuracy is: ___", id="accuracy_output",  style={'margin':"1em"}),
                html.P("The F1 Score is: ___", id="f1_output",  style={'margin':"1em"}),

                
                html.Div(
                    children=[
                    dcc.Input(id='input_vals', style={'width': '10em'}),
                    html.Button('Predict', id='predict_button', style={'padding':'.5em'}),
                    html.P("Predicted income group is: ", id="pred_output")
                    ],
                style={'display': 'flex', 'margin':'auto', 'alignItems': 'center', 'justify-content': 'center', 'gap':'1em', 'margin-top': '1em', 'width':'80%'}
                ),
            ],
            style={'display': 'flex', 'flex-direction':'column', 'alignItems': 'center', 'justify-content': 'center', 'width':'80%', 'margin':'auto', 'margin-top':'1em', 'padding':'1em'}


        ),
    ]
)

#GETTING THE CSV, PREPROCESSING & DYNAMIC DROPDOWN 
@app.callback(
            Output('select_target', 'options'),
            Input('file_upload_comp', 'contents'),
            State('file_upload_comp', 'filename'),
            prevent_initial_call=True
            )
def load_csv(contents, filename):
    global df
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)

    columns = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]

    df = pd.read_csv(io.StringIO(decoded.decode('utf-8')), header=None, names=columns, na_values='?', skipinitialspace=True)

    #PREPROCESSING
 
    df = df.drop(columns="fnlwgt") #it is a census sampling weight & not predictive => removing it
    df = df.drop(columns="education-num") #redundant column, we have education column already
    
    dropdown_options = []
    for col in df.columns:
        dropdown_options.append({
            "label":col,
            "value":col
        })


    return dropdown_options

#UPDATE GRAPH RADIO BUTTONS & TRAIN CHECKLIST UPON UPADTE ON TARGET DROPDOWN
@app.callback(
            Output('train_checklist', 'options'),
            Output('graph1_radio', 'options'),
            Output('graph2_radio', 'options'),

            Input('select_target', 'value'),
            prevent_initial_call=True
)

def update_selectors(selected_target):
    checklist_options = []
    for col in df.columns:
        if col==selected_target: #we don't want the target to be in features checklist
            continue
        checklist_options.append({
            "label":col,
            "value":col
        })
    
    radio_options_cat = []
    nonNumeric = df.select_dtypes(exclude='number')
    for col in nonNumeric.columns:
        if col==selected_target:  #we don't want the target to be compared to target
            continue
        radio_options_cat.append({
            "label":col,
            "value":col
        })

    radio_options_num = []
    numeric = df.select_dtypes(include='number')
    for col in numeric.columns:
        if col==selected_target: #we don't want the target to be compared to target
            continue
        radio_options_num.append({
            "label":col,
            "value":col
        })


    return checklist_options, radio_options_cat, radio_options_num

#UPDATE GRAPH1 (CLASS DISTRIBUTION FOR CATEGORICAL FEATURES)
@app.callback(
        Output('graph_comp1','figure'),
        Input('graph1_radio', 'value'),
        State('select_target', 'value'),
        prevent_initial_call=True
)
def class_distribution_graph(feature, target):
    global df
    grouped = df.groupby([feature, target]).size()

    x_axis = []
    y_axis= [] 
    group = [] # holds the >50k or <=50k
    
    for (feature_value, target_value), count in grouped.items():
        x_axis.append(feature_value)
        y_axis.append(count)
        group.append(target_value)
    

    fig = px.bar(x=x_axis, y=y_axis, title='Class Distribution', barmode='group', color=group, template='simple_white').update_layout({"title_x": 0.5,"width":600,"height":500,"yaxis_title":"count", "xaxis_title":f"{feature}"})

    return fig

#UPDATE GRAPH2 (BOX PLOT FOR INCOME VS NUMERICAL FEATURE)
@app.callback(
        Output('graph_comp2','figure'),
        Input('graph2_radio', 'value'),
        State('select_target', 'value'),
        prevent_initial_call=True
)
def boxPlot_graph(feature, target):
    global df

    fig = px.box(df, x=target, y=feature, title=f'Box Plot of {target} vs. {feature}', template='simple_white').update_layout({"title_x": 0.5,"width":600,"height":500})

    return fig

    
#TRAIN PIPELINE USING CHECKLIST FEATURES
@app.callback(
            Output('accuracy_output', 'children'),
            Output('f1_output', 'children'),
            Input('train_button', 'n_clicks'),
            State('train_checklist', 'value'),
            State('select_target', 'value'),

            prevent_initial_call=True
)

def train_model(n_clicks, features, target):
    global df
    global pipeline

    #early returns in case of errors
    if target is None:
        return "Error: Select a target.", ""

    if not features:
        return "Error: Select at least one feature.", ""

    local_df = df.copy()
    features = list(features)
    keepCols = features+[target]
    local_df = local_df[keepCols]

    y=local_df[target]

    #binary Mappings
    y = local_df[target].map({'<=50K': 0, '>50K': 1})

    if 'sex' in local_df.columns:
        local_df['sex'] = local_df['sex'].map({'Male': 1, 'Female': 0})

    X = local_df.drop(columns=[target])



    numericalCols = {'age', 'capital-gain', 'capital-loss', 'hours-per-week', 'sex'}

    nominal = {'native-country', 'race', 'relationship', 'occupation', 'marital-status', 'workclass'}
    ordinal  = {'education'}

    educationOrder = ['Preschool', "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th", "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors", "Masters", "Prof-school", "Doctorate"]


    numeric_cols = []
    ordinal_cols = []
    nominal_cols = []

    for col in X.columns:
        if col in numericalCols:
            numeric_cols.append(col)

        elif col in ordinal:
            ordinal_cols.append(col)
        elif col in nominal:
            nominal_cols.append(col)

    transformers = []

    #current dataset doesn't have missing numerical values. However, necessary for future datasets 
    #no standardization needed for decision tree.
    transformers.append(( 
        "numerical",
        Pipeline([
            ('imputer', SimpleImputer(strategy='median')) 
        ]),
        numeric_cols
    ))

    #nominal data is one hot encoded & missing values are replaced with Unkown
    transformers.append((
        "nominal",
        Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ("nominal", OneHotEncoder(handle_unknown="ignore")),
        ]),
        nominal_cols
    
    ))

    #ordinal data (currently only education) is ordered in numerical order 
    transformers.append((
        "ordinal",
        Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ("ordinal", OrdinalEncoder(categories=[educationOrder], handle_unknown="use_encoded_value", unknown_value=-1))
        ]),
        ordinal_cols
    ))



    preprocessor = ColumnTransformer(transformers=transformers)

    pipeline = Pipeline([("preprocessor", preprocessor), ("decTree", DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_leaf=5, min_samples_split=2))])
    #these are the found optimal hyperparameters from grid search in Stage 2


    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=.2, train_size=.8, random_state=42)

    pipeline.fit(x_train, y_train)

    decTree_test_accuracy = accuracy_score(y_test, pipeline.predict(x_test))
    decTree_test_f1 = f1_score(y_test, pipeline.predict(x_test))

    return f"The Accuracy is: {decTree_test_accuracy}", f"The F1 Score is: {decTree_test_f1}"

#PREDICT INCOME CLASS
@app.callback(
    Output('pred_output', 'children'),
    Input('predict_button', 'n_clicks'),
    State('input_vals', 'value'), #user input, assumtion is user types comma seperated in the order of selected features left to right
    State('train_checklist', 'value'),
    prevent_initial_call=True
)
def predict_income(n_clicks, input_value, features):
    global pipeline
    if pipeline is None:
        return "Predicted income is: Error - Train the pipeline first"
        
    if not input_value or not features:
        return "Predicted income is: Error - Provide input and select features"
        
    values = [v.strip() for v in input_value.split(',')]
    
    if len(features) != len(values):
        return f"Predicted income is: Error - Expected {len(features)} comma-separated values, but got {len(values)}."
        
    try:
        row = dict(zip(features, values))
        
        #convert numeric features to int since inputs come as strings
        numericalCols = {'age', 'capital-gain', 'capital-loss', 'hours-per-week'}
        for col in features:
            if col in numericalCols and col in row:
                try:
                    row[col] = int(row[col])
                except ValueError:
                    pass
            if 'sex' in row:
                row['sex'] = {'Male': 1, 'Female': 0}.get(row['sex'], row['sex'])
        
        user_input_df = pd.DataFrame([row])
        prediction = pipeline.predict(user_input_df)[0]
        label = ">50K" if prediction == 1 else "<=50K"
        
        return f"Predicted income is: {label}"
    except Exception as e:
        return f"Predicted income is: Error - {e}"



if __name__ == '__main__':
    app.run(debug=True)
