"""Preprocessing shared by pill training and inference."""

import cv2


MARGIN = 0.03


def pill_box(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, img.shape[1], img.shape[0]
    return cv2.boundingRect(max(contours, key=cv2.contourArea))


def crop_pill(img, size):
    height, width = img.shape[:2]
    x, y, box_width, box_height = pill_box(img)
    mx, my = int(MARGIN * box_width), int(MARGIN * box_height)
    crop = img[max(0, y-my):min(height, y+box_height+my),
               max(0, x-mx):min(width, x+box_width+mx)]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), crop, (box_width, box_height)
