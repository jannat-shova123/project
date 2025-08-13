import os
import pandas as pd
import numpy as np
from flask import Flask, request, render_template_string
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

df = pd.read_csv('weather.csv')
df = df.ffill()

feature_cols = ['Relative Humidity', 'Rainfall', 'Wind Speed']
target_col = 'Max Temp'

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

app = Flask(__name__)
API_KEY = "f0d822fa543726700733a49ac5329ec2"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>5 Day Weather Forecast</title>
</head>
<body>
    <h2>বাংলাদেশের ৫ দিনের আবহাওয়া পূর্বাভাস</h2>
    <form method="POST">
        শহরের নাম (যেমন Dhaka): <input type="text" name="city" required>
        <input type="submit" value="পূর্বাভাস দেখুন">
    </form>

    {% if error %}
        <p style="color:red;">{{ error }}</p>
    {% endif %}

    {% if forecast %}
        <h3>{{ city }}</h3>
        <table border="1" cellpadding="5">
            <tr><th>তারিখ</th><th>সর্বোচ্চ তাপমাত্রা (°C)</th><th>বৃষ্টি হবে?</th></tr>
            {% for day in forecast %}
                <tr>
                    <td>{{ day['date'] }}</td>
                    <td>{{ day['temp'] }}</td>
                    <td>{{ day['rain'] }}</td>
                </tr>
            {% endfor %}
        </table>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    forecast = None
    city_name = None
    error = None

    if request.method == "POST":
        city = request.form["city"]
        city_name = city

        # OpenWeather 5 Day / 3 Hour Forecast API
        url = f"http://api.openweathermap.org/data/2.5/forecast?q={city},BD&units=metric&appid={API_KEY}"
        res = requests.get(url)

        if res.status_code == 200:
            data = res.json()
            daily_data = {}
            count = 0

            for entry in data["list"]:
                date_str = datetime.utcfromtimestamp(entry["dt"]).strftime("%Y-%m-%d")
                if date_str not in daily_data:
                    humidity = entry["main"]["humidity"]
                    rain = entry.get("rain", {}).get("3h", 0)
                    wind_speed = entry["wind"]["speed"]

                    # ML Model prediction
                    input_features = np.array([[humidity, rain, wind_speed]])
                    predicted_temp = model.predict(input_features)[0]
                    rain_status = "হ্যাঁ" if rain > 0 else "না"

                    daily_data[date_str] = {"temp": round(predicted_temp,2), "rain": rain_status}
                    count += 1

                if count >= 5:
                    break

            forecast = []
            for date_str, values in daily_data.items():
                forecast.append({"date": date_str, "temp": values["temp"], "rain": values["rain"]})
        else:
            error = "শহরের নাম সঠিক নয় অথবা ডেটা পাওয়া যায়নি। আবার চেষ্টা করুন।"

    return render_template_string(HTML_TEMPLATE, forecast=forecast, city=city_name, error=error)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)