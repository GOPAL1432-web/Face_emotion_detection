import cv2
import numpy as np
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk
from keras.models import load_model

# Load models
face_classifier = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# FIX → Load model without optimizer (avoids 'lr' error)
emotion_model = load_model('emotion_model.h5', compile=False)

labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face & Emotion Detection App")
        self.root.geometry("800x600")
        self.root.configure(bg="#1e1e1e")

        self.camera_running = False

        # GUI title
        Label(root, text="Face & Emotion Detection", 
              font=("Arial", 22, "bold"), fg="white", bg="#1e1e1e").pack(pady=10)

        # Video display area
        self.video_label = Label(root, bg="black")
        self.video_label.pack(pady=10)

        # Buttons
        btn_frame = Frame(root, bg="#1e1e1e")
        btn_frame.pack(pady=20)

        self.start_btn = Button(btn_frame, text="Start Camera", 
                                command=self.start_camera, font=("Arial", 14),
                                width=12, bg="green", fg="white")
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = Button(btn_frame, text="Stop", 
                               command=self.stop_camera, font=("Arial", 14),
                               width=12, bg="red", fg="white")
        self.stop_btn.grid(row=0, column=1, padx=10)


    def start_camera(self):
        if not self.camera_running:
            self.camera_running = True
            self.cap = cv2.VideoCapture(0)
            self.update_frame()

    def stop_camera(self):
        if self.camera_running:
            self.camera_running = False
            self.cap.release()
            self.video_label.config(image="")
            messagebox.showinfo("Camera", "Camera stopped successfully")

    def update_frame(self):
        if self.camera_running:
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_classifier.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    face_roi = gray[y:y+h, x:x+w]
                    face_roi = cv2.resize(face_roi, (64,64))     # FIXED
                    face_roi = face_roi.astype("float") / 255.0
                    face_roi = np.reshape(face_roi, (1,64,64,1))  # FIXED

                    prediction = emotion_model.predict(face_roi)
                    label = labels[prediction.argmax()]

                    cv2.putText(frame, label, (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                # Convert frame to Tkinter format
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=img)

                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)

            self.video_label.after(10, self.update_frame)


# Run app
root = Tk()
app = EmotionApp(root)
root.mainloop()
