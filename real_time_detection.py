import cv2
import numpy as np
import joblib

# Load the trained KNN model
model = joblib.load('sign_language_model2.pkl')

def recognize_sign(image):
    # Preprocess the image
    image = cv2.resize(image, (64, 64))  # Resize to 64x64 pixels
    image = image.flatten()  # Flatten the image
    image = np.expand_dims(image, axis=0)  # Add batch dimension

    # Predict the sign
    prediction = model.predict(image)
    predicted_class = prediction[0]

    return predicted_class

# Access the camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image")
        break

    # Process the frame for sign recognition
    recognized_sign = recognize_sign(frame)

    # Display the recognized sign on the frame
    cv2.putText(frame, str(recognized_sign), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Show the frame
    cv2.imshow('Real-time Sign Language Detection', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()
