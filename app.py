# ===============================
# Mood2Music: Emotion-Based Music Recommender (Streamlit Live)
# ===============================

import cv2
import numpy as np
from keras.models import load_model
import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# -------------------------------
# Load Trained Emotion Model
# -------------------------------
model = load_model("models/emotion_model.keras")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# -------------------------------
# Spotify Authentication
# -------------------------------
SPOTIFY_CLIENT_ID = "511a9806de61495daad999855ca3647d"
SPOTIFY_CLIENT_SECRET = "1b8e2f20f04b4581b644aa776c56bb81"

sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
    client_id=SPOTIFY_CLIENT_ID,
    client_secret=SPOTIFY_CLIENT_SECRET
))

# -------------------------------
# Spotify Song Fetch Function
# -------------------------------
def get_spotify_songs(mood_label, limit=10):
    mood_map = {
        "Happy": "happy",
        "Sad": "sad",
        "Angry": "angry",
        "Fear": "relaxing",
        "Neutral": "chill",
        "Surprise": "excited",
        "Disgust": "calm"
    }
    query = mood_map.get(mood_label, "happy")
    results = sp.search(q=query, type="track", limit=limit)
    songs = []
    for track in results['tracks']['items']:
        songs.append({
            "name": track['name'],
            "artist": track['artists'][0]['name'],
            "url": track['external_urls']['spotify']
        })
    return songs

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎵 Mood2Music: Live Emotion-Based Music Recommender")

if st.button("Detect Mood & Get Songs"):
    stframe = st.empty()
    cap = cv2.VideoCapture(0)
    emotion_detected = None

    while True:
        ret, frame = cap.read()
        if not ret:
            st.warning("Cannot access camera")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48,48), interpolation=cv2.INTER_AREA)
            roi = roi_gray.astype('float')/255.0
            roi = np.expand_dims(roi, axis=0)
            roi = np.expand_dims(roi, axis=-1)

            preds = model.predict(roi)[0]
            emotion_detected = emotion_labels[preds.argmax()]

            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.putText(frame, emotion_detected, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame, channels="RGB")

        if emotion_detected:
            break

    cap.release()
    if emotion_detected:
        st.success(f"Detected Mood: {emotion_detected}")
        songs = get_spotify_songs(emotion_detected)
        for song in songs:
            st.markdown(f"[{song['name']} - {song['artist']}]({song['url']})")
    else:
        st.warning("No face detected. Try again!")
