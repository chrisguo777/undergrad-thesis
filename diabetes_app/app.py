from flask import Flask, render_template, request
import xgboost as xgb
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# 特征名（顺序要和训练时一致）
feature_names = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
]

# 启动日志
print("Flask app is starting...")

# 加载模型
model_path = os.path.join(os.path.dirname(__file__), "model", "fixed_model.xgb")
print("Model path:", model_path)
fixed_model = xgb.Booster()
fixed_model.load_model(model_path)
print("Model loaded successfully.")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None
    if request.method == "POST":
        # 获取用户输入
        values = [float(request.form[f]) for f in feature_names]
        input_df = pd.DataFrame([values], columns=feature_names)
        dmatrix = xgb.DMatrix(input_df)
        proba = fixed_model.predict(dmatrix)[0]
        prediction = int(np.argmax(proba))
    return render_template("index.html", feature_names=feature_names, prediction=prediction, proba=proba)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)