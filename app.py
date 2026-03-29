from flask import Flask, render_template, jsonify, Response, make_response
import requests
from datetime import datetime
import cv2
import threading
import numpy as np
import math
import time

app = Flask(__name__)

NASA_API_KEY = "ecc1b91908f421c3754ba8fa08c4cb65"
TURKEY_BOUNDS = "25,35,45,43"
TELEGRAM_TOKEN = "8622070199:AAGi2OmwdP4lUJvlF0aH4mMVdkUVih35v_I"
TELEGRAM_CHAT_ID = "7196279222"
WEATHER_API_KEY = "87f13485ee845e6f0f4cbc895d81c3b2"
last_fire_alert_time = 0
picam = None

def get_camera():
    global picam
    if picam is None:
        try:
            from picamera2 import Picamera2
            picam = Picamera2()
            picam.configure(picam.create_preview_configuration(main={"size": (320, 240), "format": "RGB888"}))
            picam.start()
            time.sleep(2)
        except Exception as e:
            print(f"Kamera hatasi: {e}")
            picam = None
    return picam

def detect_fire(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([140, 255, 255])
    lower_purple = np.array([140, 80, 80])
    upper_purple = np.array([160, 255, 255])
    mask1 = cv2.inRange(hsv, lower_blue, upper_blue)
    mask2 = cv2.inRange(hsv, lower_purple, upper_purple)
    mask = cv2.bitwise_or(mask1, mask2)
    fire_pixels = cv2.countNonZero(mask)
    total_pixels = frame.shape[0] * frame.shape[1]
    fire_ratio = fire_pixels / total_pixels
    return fire_ratio > 0.02, fire_ratio, mask

def send_telegram(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        requests.post(url, json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML"
        }, timeout=5)
    except Exception as e:
        print(f"Telegram hatasi: {e}")

def fetch_fire_data():
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{NASA_API_KEY}/MODIS_NRT/{TURKEY_BOUNDS}/1"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            lines = response.text.strip().split('\n')
            fires = []
            if len(lines) > 1:
                headers = lines[0].split(',')
                for line in lines[1:]:
                    values = line.split(',')
                    if len(values) >= len(headers):
                        row = dict(zip(headers, values))
                        try:
                            fires.append({
                                'lat': float(row.get('latitude', 0)),
                                'lon': float(row.get('longitude', 0)),
                                'brightness': float(row.get('brightness', 0)),
                                'confidence': row.get('confidence', 'n'),
                                'acq_date': row.get('acq_date', ''),
                                'acq_time': row.get('acq_time', '')
                            })
                        except:
                            pass
            return fires
    except Exception as e:
        print(f"NASA API Hatasi: {e}")
    return [
        {'lat': 39.9334, 'lon': 32.8597, 'brightness': 340.0, 'confidence': 'h', 'acq_date': '2026-03-29', 'acq_time': '1200'},
        {'lat': 38.4192, 'lon': 27.1287, 'brightness': 320.0, 'confidence': 'n', 'acq_date': '2026-03-29', 'acq_time': '1300'},
        {'lat': 37.0, 'lon': 35.3213, 'brightness': 355.0, 'confidence': 'h', 'acq_date': '2026-03-29', 'acq_time': '1100'},
    ]

def fetch_earthquake_data():
    try:
        url = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&minmagnitude=3&minlatitude=35&maxlatitude=43&minlongitude=25&maxlongitude=45&limit=20"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            earthquakes = []
            for eq in data['features']:
                try:
                    props = eq['properties']
                    coords = eq['geometry']['coordinates']
                    earthquakes.append({
                        'lat': float(coords[1]),
                        'lon': float(coords[0]),
                        'mag': float(props.get('mag', 0)),
                        'depth': float(coords[2]),
                        'date': datetime.fromtimestamp(props['time']/1000).strftime('%Y-%m-%d %H:%M'),
                        'location': props.get('place', 'Turkiye')
                    })
                except:
                    pass
            if earthquakes:
                return earthquakes
    except Exception as e:
        print(f"Deprem API hatasi: {e}")
    return [
        {'lat': 38.4, 'lon': 43.3, 'mag': 4.2, 'depth': 10.0, 'date': '2026-03-29', 'location': 'Van'},
        {'lat': 37.5, 'lon': 36.9, 'mag': 3.8, 'depth': 7.0, 'date': '2026-03-29', 'location': 'Kahramanmaras'},
        {'lat': 39.9, 'lon': 39.8, 'mag': 5.1, 'depth': 15.0, 'date': '2026-03-29', 'location': 'Erzincan'},
        {'lat': 36.8, 'lon': 30.7, 'mag': 3.5, 'depth': 8.0, 'date': '2026-03-29', 'location': 'Antalya'},
    ]

def fetch_weather(lat, lon):
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={WEATHER_API_KEY}&units=metric&lang=tr"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                'temp': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'wind_speed': data['wind']['speed'],
                'wind_deg': data['wind']['deg'],
                'description': data['weather'][0]['description'],
                'city': data['name']
            }
    except Exception as e:
        print(f"Hava durumu hatasi: {e}")
    return None

def predict_fire_spread(fire_lat, fire_lon, wind_speed, wind_deg):
    rad = math.radians(wind_deg)
    spread_distance = wind_speed * 0.5
    spread_lat = fire_lat + spread_distance * math.cos(rad) * 0.01
    spread_lon = fire_lon + spread_distance * math.sin(rad) * 0.01
    return spread_lat, spread_lon

def calculate_safe_route(team_lat, team_lon, target_lat, target_lon, danger_zones):
    route = [[team_lat, team_lon], [target_lat, target_lon]]
    direct_safe = True
    for zone in danger_zones:
        d = math.sqrt((zone['lat'] - team_lat)**2 + (zone['lon'] - team_lon)**2)
        if d < 0.5:
            direct_safe = False
            mid_lat = (team_lat + target_lat) / 2 + 0.3
            mid_lon = (team_lon + target_lon) / 2 + 0.3
            route = [[team_lat, team_lon], [mid_lat, mid_lon], [target_lat, target_lon]]
            break
    return route, direct_safe

def generate_frames():
    global picam, last_fire_alert_time
    while True:
        try:
            cam = get_camera()
            if cam is None:
                time.sleep(1)
                continue
            frame = cam.capture_array()
            fire_detected, fire_ratio, mask = detect_fire(frame)
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if fire_detected:
                cv2.putText(bgr_frame, f'ATES TESPIT! ({fire_ratio*100:.1f}%)',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.rectangle(bgr_frame, (0, 0),
                    (bgr_frame.shape[1]-1, bgr_frame.shape[0]-1), (0, 0, 255), 4)
                now = time.time()
                if now - last_fire_alert_time > 30:
                    last_fire_alert_time = now
                    threading.Thread(target=send_telegram, args=(
                        f"ATES TESPIT EDILDI!\nSaha kamerasi alarm verdi!\nTespit orani: {fire_ratio*100:.1f}%\nSaat: {datetime.now().strftime('%H:%M:%S')}",
                    )).start()
            ret, buffer = cv2.imencode('.jpg', bgr_frame)
            if ret:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.1)
        except Exception as e:
            print(f"Frame hatasi: {e}")
            picam = None
            time.sleep(1)

@app.route('/')
def index():
    resp = make_response(render_template('index.html'))
    resp.headers['Content-Security-Policy'] = "default-src * 'unsafe-inline' 'unsafe-eval' data: blob:;"
    return resp

@app.route('/game')
def game():
    resp = make_response(render_template('game.html'))
    resp.headers['Content-Security-Policy'] = "default-src * 'unsafe-inline' 'unsafe-eval' data: blob:;"
    return resp

@app.route('/api/fires')
def get_fires():
    fires = fetch_fire_data()
    return jsonify({
        'fires': fires,
        'total': len(fires),
        'high_confidence': len([f for f in fires if f['confidence'] == 'h']),
        'nominal': len([f for f in fires if f['confidence'] == 'n']),
        'last_update': datetime.now().strftime('%H:%M:%S')
    })

@app.route('/api/earthquakes')
def get_earthquakes():
    earthquakes = fetch_earthquake_data()
    return jsonify({'earthquakes': earthquakes, 'total': len(earthquakes)})

@app.route('/api/route/<t_lat>/<t_lon>/<d_lat>/<d_lon>')
def get_route(t_lat, t_lon, d_lat, d_lon):
    t_lat, t_lon, d_lat, d_lon = float(t_lat), float(t_lon), float(d_lat), float(d_lon)
    fires = fetch_fire_data()
    danger_zones = [f for f in fires if f['confidence'] == 'h']
    route, is_direct = calculate_safe_route(t_lat, t_lon, d_lat, d_lon, danger_zones)
    dist = math.sqrt((d_lat - t_lat)**2 + (d_lon - t_lon)**2) * 111
    return jsonify({
        'route': route,
        'is_direct': is_direct,
        'distance_km': round(dist, 1),
        'danger_zones': len(danger_zones)
    })

@app.route('/api/weather/<lat>/<lon>')
def get_weather(lat, lon):
    weather = fetch_weather(float(lat), float(lon))
    if weather:
        fires = fetch_fire_data()
        spread_zones = []
        for fire in fires:
            slat, slon = predict_fire_spread(
                fire['lat'], fire['lon'],
                weather['wind_speed'], weather['wind_deg']
            )
            spread_zones.append({'lat': slat, 'lon': slon})
        weather['spread_zones'] = spread_zones
        return jsonify(weather)
    return jsonify({'error': 'Veri alinamadi'})

@app.route('/api/hospitals/<lat>/<lon>')
def get_hospitals(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
        overpass_url = "https://overpass-api.de/api/interpreter"
        query = f'[out:json][timeout:25];node["amenity"="hospital"](around:50000,{lat},{lon});out 5;'
        response = requests.post(overpass_url, data=query, timeout=15)
        data = response.json()
        hospitals = []
        for el in data['elements'][:5]:
            hlat = el.get('lat')
            hlon = el.get('lon')
            if hlat and hlon:
                dist = math.sqrt((float(hlat)-lat)**2 + (float(hlon)-lon)**2) * 111
                hospitals.append({
                    'lat': float(hlat),
                    'lon': float(hlon),
                    'name': el.get('tags', {}).get('name', 'Hastane'),
                    'distance_km': round(dist, 1)
                })
        hospitals.sort(key=lambda x: x['distance_km'])
        return jsonify({'hospitals': hospitals[:3], 'total': len(hospitals[:3])})
    except Exception as e:
        print(f"Hastane hatasi: {e}")
        return jsonify({'hospitals': [], 'total': 0})

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Sistem baslatiliyor: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
