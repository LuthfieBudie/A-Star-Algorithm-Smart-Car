import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
import heapq
import time 
import requests

target_size = (640, 480)

def send_command_to_esp32(command): 
    try:
        url = "http://192.168.141.149/{}".format(command)
        response = requests.get(url, timeout=0.5)
        print("Command sent:", command, "Status:", response.status_code)
    except requests.exceptions.RequestException as e:
        print("Failed to send command:", e)

 
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
#
def is_line_crossing_red(pt1, pt2, red_mask, threshold_ratio=0.3, min_count=30, num_samples=100):
    x_values = np.linspace(pt1[0], pt2[0], num_samples).astype(int)
    y_values = np.linspace(pt1[1], pt2[1], num_samples).astype(int)

    red_hits = 0
    for x, y in zip(x_values, y_values):
        if 0 <= x < red_mask.shape[1] and 0 <= y < red_mask.shape[0]:
            if red_mask[y, x] > 0:
                red_hits += 1

    return red_hits >= min_count and (red_hits / num_samples) >= threshold_ratio

def is_line_inside_red_area(pt1, pt2, red_mask):
    mask = np.zeros_like(red_mask)
    cv2.line(mask, pt1, pt2, 255, 1)
    overlap = cv2.bitwise_and(mask, red_mask)
    overlap_count = cv2.countNonZero(overlap)
    total_line_pixels = cv2.countNonZero(mask)
    return overlap_count > 0.9 * total_line_pixels if total_line_pixels > 0 else False

def is_line_too_long(pt1, pt2, max_length=250
                     ):  # nilai max_length bisa diubah sesuai skala video
    return euclidean_distance(pt1, pt2) > max_length

def is_valid_line(pt1, pt2, red_mask):
    if is_line_too_long(pt1, pt2):
        return False
    return is_line_crossing_red(pt1, pt2, red_mask) and is_line_inside_red_area(pt1, pt2, red_mask)

def astar_path(start, goal, blue_points, red_mask):
    all_pts = [start] + blue_points + [goal]
    neighbors = {pt: [] for pt in all_pts}
    for i in range(len(all_pts)):
        for j in range(len(all_pts)):
            if i != j and is_valid_line(all_pts[i], all_pts[j], red_mask):
                cost = euclidean_distance(all_pts[i], all_pts[j])
                neighbors[all_pts[i]].append((all_pts[j], cost))
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {pt: float('inf') for pt in all_pts}
    f_score = g_score.copy()
    g_score[start] = 0
    f_score[start] = euclidean_distance(start, goal)

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        for neighbor, cost in neighbors[current]:
            tentative_g = g_score[current] + cost
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + euclidean_distance(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    return []

def draw_valid_lines(points1, points2, red_mask, frame):
    for i, pt1 in enumerate(points1):
        for j, pt2 in enumerate(points2):
            if pt1 != pt2:
                if points1 is points2 and j <= i:
                    continue  # hindari duplikat
                if is_valid_line(pt1, pt2, red_mask):
                    cv2.line(frame, pt1, pt2, (255, 255, 255), 2)


# Global vars
saved_path = []
frozen_yellow = None
black_dot_index = 0
last_dot_time = time.time()
last_command_sent_time = 0

def process_frame(frame):
    global saved_path, frozen_yellow, black_dot_index, last_dot_time, last_command_sent_time

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    kernel = np.ones((5, 5), np.uint8)

    # Red mask
    mask1 = cv2.inRange(hsv, np.array([0, 50, 20]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 50, 20]), np.array([179, 255, 255]))
    mask3 = cv2.inRange(ycrcb, np.array([0, 140, 85]), np.array([255, 180, 135]))
    red_mask = cv2.bitwise_or(cv2.bitwise_or(mask1, mask2), mask3)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask = cv2.dilate(red_mask, kernel, iterations=1)

    # Blue mask
    blue_mask = cv2.inRange(hsv, np.array([90, 80, 30]), np.array([130, 255, 255]))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    blue_mask = cv2.dilate(blue_mask, kernel, iterations=1)

    # Yellow mask
    yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([35, 255, 255]))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.dilate(yellow_mask, kernel, iterations=1)

    # Green mask
    green_mask = cv2.inRange(hsv, np.array([35, 60, 30]), np.array([85, 255, 150]))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    green_mask = cv2.dilate(green_mask, kernel, iterations=1)

    # Brown mask
    brown_mask = cv2.inRange(hsv, np.array([10, 100, 50]), np.array([20, 255, 230]))  # rentang HSV untuk coklat, bisa disesuaikan
    brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_OPEN, kernel)
    brown_mask = cv2.dilate(brown_mask, kernel, iterations=1)

    # cyan mask
    cyan_mask = cv2.inRange(hsv, np.array([85, 100, 100]), np.array([100, 255, 255]))
    cyan_mask = cv2.morphologyEx(cyan_mask, cv2.MORPH_OPEN, kernel)
    cyan_mask = cv2.dilate(cyan_mask, kernel, iterations=1)

    # Purple mask
    purple_mask = cv2.inRange(hsv, np.array([125, 30, 30]), np.array([150, 255, 255]))
    purple_mask = cv2.morphologyEx(purple_mask, cv2.MORPH_OPEN, kernel)
    purple_mask = cv2.dilate(purple_mask, kernel, iterations=1)


    blue_points, green_points, yellow_points, brown_points, cyan_points, purple_points = [], [], [], [], [], []

    for cnt in cv2.findContours(purple_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) > 100:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                purple_points.append((cx, cy))
                cv2.circle(frame, (cx, cy), 6, (255, 0, 255), -1)  # ungu
    
    for cnt in cv2.findContours(cyan_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) > 100:  # filter kontur kecil agar noise tidak terdeteksi
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                cyan_points.append((cx, cy))
                cv2.circle(frame, (cx, cy), 6, (255, 255, 0), -1)
    
    for cnt in cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) > 200:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                brown_points.append((cx, cy))
                cv2.circle(frame, (cx, cy), 6, (42, 42, 165), -1)
    
    if not saved_path:
        for cnt in cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(cnt) > 200:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                    blue_points.append((cx, cy))
                    cv2.circle(frame, (cx, cy), 6, (255, 0, 0), -1)
    else:
        # Jika jalur sudah ditemukan, tidak perlu proses blue_points lagi
        blue_points = []


    if frozen_yellow is None:
        for cnt in cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(cnt) > 200:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                    frozen_yellow = (cx, cy)
                    break
    if frozen_yellow:
        cv2.circle(frame, frozen_yellow, 6, (0, 255, 255), -1)
        yellow_points.append(frozen_yellow)

    for cnt in cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) > 200:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
                green_points.append((cx, cy))
                cv2.circle(frame, (cx, cy), 6, (0, 100, 0), -1)

    draw_valid_lines(blue_points, blue_points, red_mask, frame)
    draw_valid_lines(blue_points, green_points, red_mask, frame)
    draw_valid_lines(blue_points, yellow_points, red_mask, frame)

    if len(saved_path) == 0 and green_points and yellow_points:
        saved_path = astar_path(green_points[0], yellow_points[0], blue_points, red_mask)
        black_dot_index = 0
        last_dot_time = time.time()

    if saved_path:
        for i in range(len(saved_path) - 1):
            cv2.line(frame, saved_path[i], saved_path[i + 1], (0, 255, 255), 3)

        # Pergerakan titik hitam hanya jika titik cyan, ungu, atau coklat dekat
                # Pergerakan titik hitam jika salah satu dari tiga warna mendekat
        threshold_distance = 90
        if black_dot_index < len(saved_path):
            current_black_dot = saved_path[black_dot_index]

            near = False
            for pt in cyan_points + brown_points + purple_points:
                if euclidean_distance(current_black_dot, pt) < threshold_distance:
                    near = True
                    break

            if near:
                black_dot_index += 1
                if black_dot_index >= len(saved_path):
                    black_dot_index = len(saved_path) - 1  # berhenti di akhir

            # Gambar titik hitam saat ini
            black_dot_pos = saved_path[black_dot_index]
            cv2.circle(frame, black_dot_pos, 5, (0, 0, 0), -1)


        # Gambar titik hitam saat ini
        if black_dot_index < len(saved_path):
            black_dot_pos = saved_path[black_dot_index]
            cv2.circle(frame, black_dot_pos, 5, (0, 0, 0), -1)


        if black_dot_index < len(saved_path):
            black_dot_pos = saved_path[black_dot_index]
            cv2.circle(frame, black_dot_pos, 5, (0, 0, 0), -1)

            # Cari titik cyan terdekat ke black_dot_pos
            nearest_cyan = None
            min_dist_cyan = float('inf')
            for pt in cyan_points:
                dist = euclidean_distance(black_dot_pos, pt)
                if dist < min_dist_cyan:
                    min_dist_cyan = dist
                    nearest_cyan = pt

            # Cari titik brown terdekat ke black_dot_pos
            nearest_brown = None
            min_dist_brown = float('inf')
            for pt in brown_points:
                dist = euclidean_distance(black_dot_pos, pt)
                if dist < min_dist_brown:
                    min_dist_brown = dist
                    nearest_brown = pt

            # Tentukan mana yang paling dekat
            nearest_point = None
            if nearest_cyan and nearest_brown:
                if min_dist_cyan < min_dist_brown:
                    nearest_point = nearest_cyan
                else:
                    nearest_point = nearest_brown
            elif nearest_cyan:
                nearest_point = nearest_cyan
            elif nearest_brown:
                nearest_point = nearest_brown

            # Gambar garis hitam jika ada titik yang ditemukan
            if nearest_point:
                cv2.line(frame, black_dot_pos, nearest_point, (0, 0, 0), 2)
    if saved_path and black_dot_index < len(saved_path):
        current_black_dot = saved_path[black_dot_index]
        cv2.circle(frame, current_black_dot, 6, (0, 0, 0), -1)

    # Cek titik terdekat
        all_targets = [("/right", brown_points), ("/left", cyan_points), ("/forward", purple_points)] 
        closest_cmd = None

        for cmd, pts in all_targets:
            for pt in pts:
                # Periksa apakah ada garis hitam dari titik hitam ke titik warna
                # Gunakan pendekatan garis lurus, sampling titik-titik di sepanjang garis
                line_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                cv2.line(line_mask, current_black_dot, pt, 255, 1)
                black_line = cv2.bitwise_and(line_mask, line_mask)

                if cv2.countNonZero(black_line) > 0:
                    closest_cmd = cmd
                    break
            if closest_cmd:
                break


        if closest_cmd:
            current_time = time.time()
            if current_time - last_command_sent_time >= 1:  # hanya kirim tiap 3 detik
                send_command_to_esp32(closest_cmd)
                last_command_sent_time = current_time


    
    
    return frame

# Main loop
cap = cv2.VideoCapture(0)
plt.ion()
fig, ax = plt.subplots()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera tidak tersedia")
        break

    frame = cv2.resize(frame, target_size)
    frame = process_frame(frame)

    ax.clear()
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    fig.canvas.draw()
    plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
plt.close()
