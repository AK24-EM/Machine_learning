from flask import Flask , request , render_template
import pickle 

app = Flask(__name__)

with open("/Users/aayushkamble/Desktop/Machine_learning/myvenv/Supervised_Machine_Learning/Churn_prediction/model/random.pkl" , 'rb') as f:
    random_model = pickle.load(f)

with open("/Users/aayushkamble/Desktop/Machine_learning/myvenv/Supervised_Machine_Learning/Churn_prediction/model/logistic.pkl" , 'rb') as f:
    logistic_model = pickle.load(f)

@app.route('/' ,methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/logistic' ,methods=['GET'])
def logistic():
    return render_template('logistic.html')

@app.route("/predictiondata", methods=['POST'])
def predict_datapoint():
    try:
        last_purchase_days = float(request.form['last_purchase_days'])
        avg_purchase_frequency = float(request.form['avg_purchase_frequency'])
        engagement_score = float(request.form['engagement_score'])
        customer_satisfaction = float(request.form['customer_satisfaction'])
        membership_years = float(request.form['membership_years'])

        input_data = [[
            last_purchase_days,
            avg_purchase_frequency,
            engagement_score,
            customer_satisfaction,
            membership_years
        ]]

        prediction = random_model.predict(input_data)[0]

        result = "Churn: Yes" if prediction == 1 else "Churn: No"

        return render_template("index.html", result=result)

    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")


@app.route("/logistic_prediction", methods=['POST'])
def logistic_predict():
    try:
        last_purchase_days = float(request.form['last_purchase_days'])
        avg_purchase_frequency = float(request.form['avg_purchase_frequency'])
        engagement_score = float(request.form['engagement_score'])
        customer_satisfaction = float(request.form['customer_satisfaction'])
        membership_years = float(request.form['membership_years'])

        input_data = [[
            last_purchase_days,
            avg_purchase_frequency,
            engagement_score,
            customer_satisfaction,
            membership_years
        ]]

        prediction = logistic_model.predict(input_data)[0]

        result = "Churn: Yes" if prediction == 1 else "Churn: No"

        return render_template("logistic.html", result=result)

    except Exception as e:
        return render_template("logistic.html", result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(host='0.0.0.0' , port=5001 , debug=True)

