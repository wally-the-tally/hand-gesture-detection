import cv2 as cv

img = cv.imread("Gesture Image Data/0/1.jpg")

# Convert to grayscale
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Create binary image
_, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV+cv.THRESH_OTSU)

cv.imshow("Binary", binary)
cv.waitKey(0)