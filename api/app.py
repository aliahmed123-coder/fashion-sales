from flask import Flask, jsonify, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)


def load_model():
    model_file = open(r'E:\fashion sales\model\model.pkl', 'rb')  # ضع مسار المودل هنا
    model = pickle.load(model_file)
    return model


def preprocess_input(data):
    """
    data: dict
    keys = all your columns like 'designer_names', 'condition', 'price', ...
    """
    df = pd.DataFrame([data])


    if 'created_at' in df.columns:
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['created_year'] = df['created_at'].dt.year
        df['created_month'] = df['created_at'].dt.month
        df['created_dayofweek'] = df['created_at'].dt.weekday
        df['created_quarter'] = df['created_at'].dt.quarter
        df.drop(columns=['created_at'], inplace=True)


    categorical_cols = ['designer_names','condition','location','category','type',
                        'department','title','category_path','brand','traits',
                        'shipping_options','color']  # أضف أي categorical تاني عندك

    for col in categorical_cols:
        if col in df.columns:
            # لو القيمة مش موجودة في الداتا، حط 0
            df[col] = df[col].map(lambda x: 1 if pd.notnull(x) else 0)


    if 'makeoffer' in df.columns:
        df['makeoffer'] = df['makeoffer'].astype(int)

    numeric_cols = ['price','user/seller_score/rating_average','follower_count',
                    'category_path_size','category_size']  # أضف أي numeric عندك
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    return df

@app.route('/predict', methods=['POST'])
def predict_price():
    try:
        input_data = request.json
        features = preprocess_input(input_data)
        model = load_model()
        pred = model.predict(features)
        pred = [float(x) for x in pred]
        return jsonify({'predicted_price': pred})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/')
def home():
    return render_template('index.html')
if __name__ == "__main__":
    app.run(debug=True)