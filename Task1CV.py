import cv2
import numpy as np
import os

def image_shower(image):
    cv2.namedWindow('window', cv2.WINDOW_KEEPRATIO)
    cv2.imshow('window', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Specify input and output folders
input_folder = r"C:\Users\jdhru\OneDrive\Desktop\MASTERS\MM 3\CV\Task 1\Room with ArUco Markers-20241111"
output_folder = r"C:\Users\jdhru\OneDrive\Desktop\MASTERS\MM 3\CV\Task 1\CV task 1\output_image"

# Ensure output folder exists, create if not
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Iterate through all files in the input folder
for filename in os.listdir(input_folder):
    if filename.endswith(".jpg") or filename.endswith(".png"): # Adjust file extensions as needed
        # Read the input image
        image_path = os.path.join(input_folder, filename)
        image = cv2.imread(image_path)

        # Convert image to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Load the second image (poster image)
        poster_image_path = r"C:\Users\jdhru\OneDrive\Desktop\MASTERS\MM 3\CV\Task 1\Poster\7fa39ede8ee911eeb23bbadf81d486ab_upscaled.jpeg"
        image2 = cv2.imread(poster_image_path, cv2.IMREAD_UNCHANGED)

        # Calculate corners and transform images
        height, width, _ = image2.shape
        topleft = [0, 0]
        topright = [width, 0]
        bottomright = [width, height]
        bottomleft = [0, height]

        c = np.array([topleft, topright, bottomright, bottomleft], dtype=np.float32)
        [x, y] = center = np.mean(c, axis=0)

        w = width / 6
        h = height / 6
        corner1 = (x - w / 2, y - h / 2)
        corner2 = (x + w / 2, y - h / 2)
        corner3 = (x + w / 2, y + h / 2)
        corner4 = (x - w / 2, y + h / 2)

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        parameters = cv2.aruco.DetectorParameters()

        # Create ArUco detector object
        aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

        # Detect markers using the detector object
        corners, _, _ = aruco_detector.detectMarkers(gray)

        # Check if any markers are detected
        if corners:
            # Access corners of the first detected marker
            Arucoc1 = corners[0][0][0]
            Arucoc2 = corners[0][0][1]
            Arucoc3 = corners[0][0][2]
            Arucoc4 = corners[0][0][3]

            input_corners = np.float32([corner1, corner2, corner3, corner4])
            output_corners = np.float32([Arucoc1, Arucoc2, Arucoc3, Arucoc4])

            M = cv2.getPerspectiveTransform(input_corners, output_corners)

            input_corners = np.float32([topleft, topright, bottomright, bottomleft])
            final_corners = cv2.perspectiveTransform(input_corners.reshape(-1, 1, 2), M)

            sac1 = final_corners[0, 0]
            sac2 = final_corners[1, 0]
            sac3 = final_corners[2, 0]
            sac4 = final_corners[3, 0]

            transformed_image2 = cv2.warpPerspective(image2, M, (image.shape[1], image.shape[0]))

            pts = np.array([sac1, sac2, sac3, sac4], np.int32)

            # Create mask with zeros
            mask = np.zeros_like(image)
            cv2.fillPoly(mask, [pts], (255, 255, 255))

            # Invert mask to keep everything outside the polygon area
            mask = cv2.bitwise_not(mask)

            # Apply mask to image to remove the polygon area
            image = cv2.bitwise_and(image, mask)

            # Combine images
            final_image = cv2.bitwise_or(image, transformed_image2)

            # Save the resulting image in the output folder
            # Save the resulting image in the output folder
            output_path = os.path.join(output_folder, "result_" + filename)
        if cv2.imwrite(output_path, final_image):
            print("Image saved successfully:", output_path)
        else:
            print("Error: Failed to save image:", output_path)


            # Show the resulting image
            image_shower(final_image)
    else:
            # If no markers are detected, handle the case appropriately
            print("No ArUco markers detected in the input image:", filename)
            # You may choose to skip this image or perform a different action
