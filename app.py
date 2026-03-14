# from flask import Flask, request, render_template
# import numpy as np
# import pickle

# # Load model and scaler
# model = pickle.load(open('model.pkl', 'rb'))
# sc = pickle.load(open('standardscaler.pkl', 'rb'))

# app = Flask(__name__)

# @app.route('/')
# def index():
#     # Initial page load
#     return render_template("index.html", result=None, predicted=False)


# @app.route("/predict", methods=['POST'])
# def predict():

#     N = float(request.form['Nitrogen'])
#     P = float(request.form['Phosporus'])
#     K = float(request.form['Potassium'])
#     temp = float(request.form['Temperature'])
#     humidity = float(request.form['Humidity'])
#     ph = float(request.form['pH'])
#     rainfall = float(request.form['Rainfall'])

#     features = [N, P, K, temp, humidity, ph, rainfall]
#     single_pred = np.array(features).reshape(1, -1)

#     sc_features = sc.transform(single_pred)

#     prediction = model.predict(sc_features)

#     crop_dict = {
#         1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut",
#         6: "Papaya", 7: "Orange", 8: "Apple", 9: "Muskmelon",
#         10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
#         14: "Pomegranate", 15: "Lentil", 16: "Blackgram",
#         17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
#         20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
#     }

#     crop_name = crop_dict.get(prediction[0], "Crop not found")

#     return render_template(
#         "index.html",
#         result=crop_name,
#         predicted=True
#     )


# if __name__ == "__main__":
#     app.run(debug=True)



from flask import Flask, request, render_template, redirect, url_for
import numpy as np
import pickle

model = pickle.load(open('model.pkl', 'rb'))
sc = pickle.load(open('standardscaler.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def index():
    # Always starts clean
    return render_template("index.html", result=None)

@app.route("/predict", methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        # If user refreshes the page, go back to the start
        return redirect(url_for('index'))

    # Get data from form
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['pH'])
        rainfall = float(request.form['Rainfall'])

        features = [N, P, K, temp, humidity, ph, rainfall]
        single_pred = np.array(features).reshape(1, -1)
        sc_features = sc.transform(single_pred)
        prediction = model.predict(sc_features)

        crop_dict = {
            1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut",
            6: "Papaya", 7: "Orange", 8: "Apple", 9: "Muskmelon",
            10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
            14: "Pomegranate", 15: "Lentil", 16: "Blackgram",
            17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
            20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
        }

        crop_name = crop_dict.get(prediction[0], "Unknown Crop")
        return render_template("index.html", result=crop_name)
    
    except Exception as e:
        return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True)