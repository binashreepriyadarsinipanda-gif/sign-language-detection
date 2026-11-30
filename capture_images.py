import cv2
import os

# Define the words and the number of images to capture
words = ['hello', 'thank_you', 'yes', 'no', 'i_love_you']
num_images = 10

# Create dataset directory
dataset_dir = 'dataset'
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# Create folders for each word
for word in words:
    word_dir = os.path.join(dataset_dir, word)
    if not os.path.exists(word_dir):
        os.makedirs(word_dir)

# Access the camera
cap = cv2.VideoCapture(0)

for word in words:
    print(f"Capturing images for: {word}")
    for i in range(num_images):
        ret, frame = cap.read()
        if ret:
            # Display the current frame
            cv2.imshow('Capturing Images', frame)
            # Save the image
            image_path = os.path.join(dataset_dir, word, f"{word}_{i+1}.jpg")
            cv2.imwrite(image_path, frame)
            print(f"Saved: {image_path}")
            cv2.waitKey(1000)  # Wait for 1 second before capturing the next image
        else:
            print("Failed to capture image")

# Release the camera and close windows
cap.release()
cv2.destroyAllWindows()
