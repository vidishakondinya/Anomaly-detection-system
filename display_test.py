import cv2
import numpy as np

print("Attempting to create and display a simple red circle image...")

# Create a black image (500x500 pixels, 3 color channels)
img = np.zeros((500, 500, 3), dtype=np.uint8)

# Draw a red circle in the center of the image
# (250, 250) is the center, 100 is the radius, (0, 0, 255) is BGR for red, -1 fills the circle
cv2.circle(img, (250, 250), 100, (0, 0, 255), -1)

# Display the image in a window
cv2.imshow('Test Window', img)
print("Test window display command issued. Waiting for a key press (e.g., 'q') to close.")

# Wait for a key press. This line is CRUCIAL for the window to appear and stay open.
# cv2.waitKey(0) means wait indefinitely until any key is pressed.
if cv2.waitKey(0) & 0xFF == ord('q'): # You can press 'q' or any key
    pass # Do nothing, just proceed to close

cv2.destroyAllWindows() # Close all OpenCV windows
print("Test window closed.")