import math
import time

import cv2 as cv
import numpy as np
import pymurapi as mur

boat = mur.mur_init()
BRAKE_TIME = 0.2

def clamp_angle(angle):
    """Приводит ошибку угла к диапазону [-180, 180]."""
    return (angle + 180) % 360 - 180


def calc_yaw_power(target_yaw, power=30, tol=2.0):
    """
    Считает управляющую тягу по курсу.
    При power=30 даёт точно те же числа, что были раньше (min=10, max=30, kp=0.6).
    При большем power пропорционально усиливает отклик, чтобы пересиливать кабель.
    """
    error = clamp_angle(target_yaw - boat.get_yaw())
    if abs(error) <= tol:
        return 0

    max_p = min(100, abs(power))
    min_p = min(max_p, max(10, int(max_p * 0.33)))
    kp = max_p / 50.0

    mag = min(max_p, max(min_p, int(abs(error) * kp)))
    return int(math.copysign(mag, error))


def hold_yaw(target_yaw, power=30, tol=2.0):
    """Неблокирующее удержание курса (аналог target_depth для циклов while)."""
    yaw_p = calc_yaw_power(target_yaw, power=power, tol=tol)
    boat.set_motor_power(0, yaw_p)
    boat.set_motor_power(1, -yaw_p)
    return yaw_p == 0


def stab_yaw(target_yaw, tol=2.0, power=30, timeout=5.0):
    """Блокирующий разворот на месте с настраиваемой силой power."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        yaw_p = calc_yaw_power(target_yaw, power=power, tol=tol)
        if yaw_p == 0:
            boat.set_motor_power(0, 0)
            boat.set_motor_power(1, 0)
            return True

        # Если начнёт крутиться в обратную сторону — поменяй знаки у 0 и 1 местами
        # (и в hold_yaw / timed_move_with_depth тоже).
        boat.set_motor_power(0, yaw_p)
        boat.set_motor_power(1, -yaw_p)
        time.sleep(0.05)

    boat.set_motor_power(0, 0)
    boat.set_motor_power(1, 0)
    return False


def timed_move_with_depth(
    power_xy,
    duration,
    hold_depth,
    brake_time=BRAKE_TIME,
    hold_yaw_angle=None,
    yaw_power=30,
):
    px, py = power_xy
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        yaw_p = calc_yaw_power(hold_yaw_angle, power=yaw_power) if hold_yaw_angle is not None else 0

        raw0 = py + yaw_p
        raw1 = py - yaw_p
        peak = max(abs(raw0), abs(raw1))
        if peak > 100:
            shift = (peak - 100) if (raw0 + raw1) >= 0 else -(peak - 100)
            raw0 -= shift
            raw1 -= shift

        boat.set_motor_power(0, max(-100, min(100, int(raw0))))
        boat.set_motor_power(1, max(-100, min(100, int(raw1))))
        boat.set_motor_power(4, px)
        target_depth(hold_depth)

    if brake_time > 0 and (px != 0 or py != 0):
        bx = int(-math.copysign(20, px)) if px != 0 else 0
        by = int(-math.copysign(20, py)) if py != 0 else 0
        tb = time.monotonic()
        while time.monotonic() - tb < brake_time:
            boat.set_motor_power(0, by)
            boat.set_motor_power(1, by)
            boat.set_motor_power(4, bx)
            target_depth(hold_depth)

    stop_all_motors()
    time.sleep(0.15)

def _longest_white_run(row):
    """Возвращает (length, x_left, x_right) для самого длинного белого отрезка в строке."""
    padded = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    if len(starts) == 0:
        return 0, 0, 0
    lengths = ends - starts
    idx = int(np.argmax(lengths))
    return int(lengths[idx]), int(starts[idx]), int(ends[idx] - 1)


def _fine_power(error, kp=0.8, min_p=8, max_p=15):
    mag = int(min(max_p, max(min_p, abs(error) * kp)))
    return int(math.copysign(mag, error))


def calibrate_on_handle(
    target_x_ratio=0.51,   # центр щипцов по X (на скрине ~0.51)
    target_y_ratio=0.19,   # целевая высота перекладины (0.18–0.22 — прямо под щипцами)
    handle_w_ratio=0.24,   # ширина ручки в долях ширины кадра на этой глубине (~24%)
    tol=5,                 # допуск ±5 px
    need_stable=4,         # сколько кадров подряд держать цель, чтобы погасить инерцию
):
    if not hasattr(calibrate_on_handle, "stable"):
        calibrate_on_handle.stable = 0

    image = boat.get_image_bottom()
    if image is None:
        calibrate_on_handle.stable = 0
        return False

    h, w = image.shape[:2]

    # 1. Жёсткий порог по V — оставляем тёмную ручку/разъём, отсекаем тени
    lower = np.array([0, 0, 0])
    upper = np.array([180, 255, 65])
    mask = get_mask(image, lower, upper)

    # 2. Зануляем строго щипцы (чуть выше, чем в прошлых функциях, чтобы не срезать ручку)
    gripper_y = int(h * 0.145)
    mask[0:gripper_y, int(w * 0.36):int(w * 0.65)] = 0

    # 3. Убираем швы плитки и мелкий шум
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        calibrate_on_handle.stable = 0
        return False

    main_cnt = max(contours, key=cv.contourArea)

    # Определяем, с какой стороны кадра заходит кабель (чтобы отсекать его от края перекладины)
    pts = main_cnt.reshape(-1, 2)
    margin = 5
    border_pts = pts[
        (pts[:, 0] <= margin) | (pts[:, 0] >= w - 1 - margin) |
        (pts[:, 1] <= margin) | (pts[:, 1] >= h - 1 - margin)
    ]
    cable_from_right = True
    if len(border_pts) > 0:
        cable_from_right = border_pts[:, 0].mean() > (w / 2)

    # 4. Рабочее окно (ROI) под щипцами — отсекаем тень аппарата снизу и дальний край кабеля
    y1, y2 = gripper_y, int(h * 0.45)
    x1, x2 = int(w * 0.20), int(w * 0.80)

    clean_mask = np.zeros_like(mask)
    cv.drawContours(clean_mask, [main_cnt], -1, 255, cv.FILLED)
    roi_crop = clean_mask[y1:y2, x1:x2]

    # 5. Ищем самую длинную горизонтальную полосу — это перекладина ручки
    runs = [_longest_white_run(roi_crop[r]) for r in range(roi_crop.shape[0])]
    lengths = np.array([r[0] for r in runs])
    max_len = int(lengths.max())

    if max_len < int(w * 0.12):
        calibrate_on_handle.stable = 0
        return False

    best_r = int(np.argmax(lengths))
    thresh_len = max_len * 0.80

    # Собираем все соседние строки самой перекладины для устойчивого центра по Y и X
    r_top = best_r
    while r_top > 0 and lengths[r_top - 1] >= thresh_len:
        r_top -= 1
    r_bot = best_r
    while r_bot < len(lengths) - 1 and lengths[r_bot + 1] >= thresh_len:
        r_bot += 1

    expected_w = int(w * handle_w_ratio)
    xs_center = []
    for r in range(r_top, r_bot + 1):
        length, xl, xr = runs[r]
        if length > int(expected_w * 1.15):
            if cable_from_right:
                xr = xl + expected_w
            else:
                xl = xr - expected_w
        xs_center.append((xl + xr) / 2.0)

    hx = x1 + int(round(np.mean(xs_center)))
    hy = y1 + (r_top + r_bot) // 2

    target_x = int(w * target_x_ratio)
    target_y = int(h * target_y_ratio)
    error_x = hx - target_x
    error_y = hy - target_y

    # Для отладки удобно рисовать на кадре:
    # cv.circle(image, (hx, hy), 4, (0, 0, 255), -1)         # найденный центр ручки
    # cv.circle(image, (target_x, target_y), 4, (0, 255, 0), 1)  # целевая точка

    # 6. Проверка попадания и удержания цели
    if abs(error_x) <= tol and abs(error_y) <= tol:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)
        boat.set_motor_power(4, 0)
        time.sleep(0.05)
        calibrate_on_handle.stable += 1
        if calibrate_on_handle.stable >= need_stable:
            calibrate_on_handle.stable = 0
            return True
        return False

    calibrate_on_handle.stable = 0

    if abs(error_y) > tol:
        p_y = _fine_power(error_y)
        boat.set_motor_power(0, -p_y)
        boat.set_motor_power(1, -p_y)
    else:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)

    if abs(error_x) > tol:
        p_x = _fine_power(error_x)
        boat.set_motor_power(4, -p_x)
    else:
        boat.set_motor_power(4, 0)

    time.sleep(0.04)

    boat.set_motor_power(0, 0)
    boat.set_motor_power(1, 0)
    boat.set_motor_power(4, 0)
    return False

def target_depth(depth):
    current_depth = boat.get_depth()
    depth_error = current_depth - depth
    power = max(-100, min(100, int(4 * (depth_error * 10))))

    boat.set_motor_power(2, power)
    boat.set_motor_power(3, power)
    time.sleep(0.01)
    
def stop_all_motors():
    for m in (0, 1, 2, 3, 4):
        boat.set_motor_power(m, 0)
        
    
def get_mask(image, lower, upper):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    return cv.inRange(hsv, lower, upper)


def calibrate_on_black_figure():
    image = boat.get_image_bottom()
    if image is None:
        return False

    # 1. Поднимаем V: под водой "чёрный" круг на дне светлее 50.
    # Подберите верхнее значение (обычно 90–115), глядя на саму mask.
    lower = np.array([0, 0, 0])
    upper = np.array([180, 255, 115])

    mask = get_mask(image, lower, upper)
    h, w = mask.shape

    # 2. Зануляем зону щипцов сверху по центру (подогнать под реальный кадр)
    mask[0:int(h * 0.17), int(w * 0.33):int(w * 0.67)] = 0

    # 3. Чистим шум и швы плитки, заполняем разрывы внутри круга
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False

    # 4. Ищем крупнейший контур, похожий на круг
    best_circ = None
    best_area = 0
    min_area = (h * w) * 0.01  # отсекает мелкий мусор (минимум 1% площади кадра)

    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < min_area:
            continue

        perimeter = cv.arcLength(cnt, True)
        if perimeter == 0:
            continue

        circularity = 4 * math.pi * area / (perimeter ** 2)
        if circularity > 0.65 and area > best_area:
            best_area = area
            best_circ = cnt

    if best_circ is None:
        return False

    M = cv.moments(best_circ)
    if M["m00"] == 0:
        return False

    cy = int(M["m01"] / M["m00"])
    cx = int(M["m10"] / M["m00"])
    error_y = cy - (h // 2)
    error_x = cx - (w // 2)

    if abs(error_y) <= 10 and abs(error_x) <= 10:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)
        boat.set_motor_power(4, 0)
        time.sleep(0.05)
        return True

    if abs(error_y) > 10:
        power = int(math.copysign(50 if abs(error_y) > 25 else 35, error_y))
        boat.set_motor_power(0, -power)
        boat.set_motor_power(1, -power)
    else:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)

    if abs(error_x) > 10:
        power = int(math.copysign(50 if abs(error_x) > 25 else 35, error_x))
        boat.set_motor_power(4, -power)
    else:
        boat.set_motor_power(4, 0)

    time.sleep(0.05)

    boat.set_motor_power(0, 0)
    boat.set_motor_power(1, 0)
    boat.set_motor_power(4, 0)
    return False
    
def understand_green_color():
    print("Цвет сцены - зелёный") 
    print("Нужная кнопка - зелёная")

def toch_scene():
    timed_move_with_depth((-100,0), 9, 3.5)
    time.sleep(1)
    boat.set_motor_power(4,0)
    time.sleep(1)
    boat.set_motor_power(0,100)
    boat.set_motor_power(1,100)
    time.sleep(2.8)
    understand_green_color()
    boat.set_motor_power(0,10)
    boat.set_motor_power(1,10)
    time.sleep(0.5)
    boat.set_motor_power(0,0)
    boat.set_motor_power(1,0)
    time.sleep(2)
    boat.set_motor_power(0,-100)
    boat.set_motor_power(1,-100)
    time.sleep(0.2)
    boat.set_motor_power(0,0)
    boat.set_motor_power(1,0)
    time.sleep(1)
    

def toch_buton():
    boat.set_motor_power(4,80)   
    time.sleep(1)
    boat.set_motor_power(4,0)  
    time.sleep(0.3)
    boat.set_motor_power(2,-80)
    boat.set_motor_power(3,-80)
    time.sleep(1)
    boat.set_motor_power(2,0)
    boat.set_motor_power(3,0)
    time.sleep(0.5)
    boat.set_motor_power(2,70)
    boat.set_motor_power(3,70) 
    time.sleep(1)
    boat.set_motor_power(2,0)
    boat.set_motor_power(3,0)
    time.sleep(0.3) 

def calibrate_on_black_cable():
    image = boat.get_image_bottom()
    if image is None:
        return False

    # 1. Порог V ниже, чем для круга на дне, чтобы отсечь тень кабеля и тень аппарата.
    # Точное значение (ориентировочно 55–80) нужно проверить, глядя на mask.
    lower = np.array([0, 0, 0])
    upper = np.array([180, 255, 70])

    mask = get_mask(image, lower, upper)
    h, w = mask.shape

    # 2. Зануляем зону щипцов сверху по центру
    mask[0:int(h * 0.17), int(w * 0.33):int(w * 0.67)] = 0

    # 3. Убираем шум и швы плитки
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return False

    cable = max(contours, key=cv.contourArea)
    if cv.contourArea(cable) < (h * w) * 0.005:
        return False

    # 4. Ищем свободный конец кабеля
    pts = cable.reshape(-1, 2)  # массив точек (x, y)
    margin = 5
    is_border = (
        (pts[:, 0] <= margin) |
        (pts[:, 0] >= w - 1 - margin) |
        (pts[:, 1] <= margin) |
        (pts[:, 1] >= h - 1 - margin)
    )
    border_pts = pts[is_border]

    if len(border_pts) > 0:
        # Средняя точка, где кабель выходит за край кадра
        entry = border_pts.mean(axis=0)
        # Самая дальняя от края входа точка контура — край свободного конца
        dists = np.linalg.norm(pts - entry, axis=1)
        tip = pts[np.argmax(dists)]

        # Считаем центр масс только в области вокруг кончика, чтобы целиться в центр разъёма
        cable_mask = np.zeros((h, w), dtype=np.uint8)
        cv.drawContours(cable_mask, [cable], -1, 255, cv.FILLED)

        tip_zone = np.zeros((h, w), dtype=np.uint8)
        tip_radius = int(min(h, w) * 0.18)
        cv.circle(tip_zone, (int(tip[0]), int(tip[1])), tip_radius, 255, -1)

        end_mask = cv.bitwise_and(cable_mask, tip_zone)
        M = cv.moments(end_mask)
    else:
        # Если кабель не попал в маску (виден только самый тёмный разъём)
        M = cv.moments(cable)

    if M["m00"] == 0:
        return False

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # Целевая точка: центр по X и 25% сверху по Y
    target_x = w // 2
    target_y = int(h * 0.4
    )

    error_x = cx - target_x
    error_y = cy - target_y

    if abs(error_y) <= 10 and abs(error_x) <= 10:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)
        boat.set_motor_power(4, 0)
        time.sleep(0.05)
        return True

    if abs(error_y) > 10:
        power = int(math.copysign(30 if abs(error_y) > 25 else 15, error_y))
        boat.set_motor_power(0, -power)
        boat.set_motor_power(1, -power)
    else:
        boat.set_motor_power(0, 0)
        boat.set_motor_power(1, 0)

    if abs(error_x) > 10:
        power = int(math.copysign(30 if abs(error_x) > 25 else 15, error_x))
        boat.set_motor_power(4, -power)
    else:
        boat.set_motor_power(4, 0)

    time.sleep(0.05)

    boat.set_motor_power(0, 0)
    boat.set_motor_power(1, 0)
    boat.set_motor_power(4, 0)
    return False
    
    
def take_cabel():
    timed_move_with_depth((100,-50), 6, 3.35)
    time.sleep(1)
    boat.set_motor_power(0,30)
    boat.set_motor_power(1,30)
    boat.set_motor_power(4,20)
    time.sleep(1)
    stop_all_motors()
    time.sleep(0.5)
    x = calibrate_on_black_cable()
    while not x:            
        x = calibrate_on_black_cable()
        time.sleep(0.1)
        if x:
            time.sleep(0.2)
            x = calibrate_on_black_cable()
            time.sleep(0.1)
    c_depth = boat.get_depth()
    while c_depth < 3.52:
        target_depth(3.55)
        c_depth = boat.get_depth()
        time.sleep(0.02)
    stop_all_motors()
    time.sleep(0.5)
    stop_all_motors()
    time.sleep(0.5)

    t0 = time.monotonic()
    while not calibrate_on_handle():
        target_depth(3.55)
        if time.monotonic() - t0 > 12:  # страховка от вечного зависания
            break
        time.sleep(0.05)

    stop_all_motors()
    time.sleep(0.3)

    c_depth = boat.get_depth()
    while c_depth < 3.6:
        target_depth(3.65)
        c_depth = boat.get_depth()
        time.sleep(0.02)
    stop_all_motors()
    boat.open_grabber()
    time.sleep(1)
    boat.close_grabber()
    time.sleep(1)
   
def place_cabel():
    cable_yaw_power = 60
    target_yaw = 0  # нужный курс на сцене

    c_depth = boat.get_depth()
    while c_depth > 2.8:
        target_depth(2)
        hold_yaw(target_yaw, power=cable_yaw_power)
        c_depth = boat.get_depth()
        time.sleep(0.02)
    stop_all_motors()
    time.sleep(0.2)

    # Вместо слепого set_motor_power(4, 85) + sleep(2) — идём боком, держа и глубину, и курс
    timed_move_with_depth((85, 0), 2.0, 2.8, brake_time=0, hold_yaw_angle=target_yaw, yaw_power=cable_yaw_power)
    time.sleep(0.1)

    timed_move_with_depth((0, 100), 3.4, 2.35, hold_yaw_angle=target_yaw, yaw_power=cable_yaw_power)
    time.sleep(0.1)

    boat.set_motor_power(2, -20)
    boat.set_motor_power(3, -20)
    time.sleep(1.2)
    boat.set_motor_power(2, 0)
    boat.set_motor_power(3, 0)
    time.sleep(0.1)
    boat.open_grabber()
    time.sleep(1.2)

    c_depth = boat.get_depth()
    while c_depth > 2.45:
        target_depth(2.2)
        c_depth = boat.get_depth()
        time.sleep(0.02)
    stop_all_motors()
    boat.close_grabber()
    time.sleep(0.2)
    
    
def return_to_xd1():
    boat.set_motor_power(0,-100)
    boat.set_motor_power(1,-100)
    time.sleep(1.2)
    timed_move_with_depth((30,-45), 2.1, 3.5)
    time.sleep(1)
    timed_move_with_depth((0,-20), 2, 3.5)
    time.sleep(1)
    x = calibrate_on_black_figure()
    while not x:
        x = calibrate_on_black_figure()
        time.sleep(0.1)
        if x:
            time.sleep(0.2)
            x = calibrate_on_black_figure()
            time.sleep(0.1)

def return_to_xd2():
    stab_yaw(0)
    time.sleep(0.2)
    boat.set_motor_power(0,-100)
    boat.set_motor_power(1,-100)
    time.sleep(1.2)   
    timed_move_with_depth((100,-45), 2, 3.5)
    time.sleep(1)
    timed_move_with_depth((0,-20), 2, 3.5)
    time.sleep(1)
    x = calibrate_on_black_figure()
    while not x:
        x = calibrate_on_black_figure()
        time.sleep(0.1)
        if x:
            time.sleep(0.2)
            x = calibrate_on_black_figure()
            time.sleep(0.1)
            
def place_xd1():
    timed_move_with_depth((-100,78), 3.4, 2.4)
    time.sleep(1)
    boat.set_motor_power(4,-100)
    time.sleep(0.2)
    boat.set_motor_power(4,0)
    time.sleep(0.5)
    boat.set_motor_power(2,-80)
    boat.set_motor_power(3,-80)
    boat.set_motor_power(1,-30)
    boat.set_motor_power(0,-30)
    time.sleep(1)
    boat.set_motor_power(2,0)
    boat.set_motor_power(3,0)
    boat.set_motor_power(1,0)
    boat.set_motor_power(0,0)
    time.sleep(0.2)
    boat.open_grabber()
    time.sleep(1.2)

def place_xd2():
    # От второй заглушки до красного порта, рядом с жёлтым.
    stab_yaw(0)
    timed_move_with_depth((-100, 78), 4.1, 2.4, hold_yaw_angle=0)
    if not _align_over_target(_red_port_center, 2.05, 0.42):
        raise RuntimeError("Красный порт не найден. Заглушка осталась в захвате.")

    timed_move_with_depth((0, 0), 2.8, 2.79, hold_yaw_angle=0)
    boat.open_grabber()
    time.sleep(1.2)
    timed_move_with_depth((0, 0), 2.0, 2.2, hold_yaw_angle=0)


def return_to_start():
    # Рамка находится слева и позади красного порта.
    timed_move_with_depth((90, -66), 4.8, 2.5, hold_yaw_angle=0)
    for shift in (0, 34, -68, 34):
        if shift:
            timed_move_with_depth((shift, 0), 1.4, 2.55, hold_yaw_angle=0)
        if _align_over_target(_start_frame_center, 2.55, 0.50, timeout=4):
            stop_all_motors()
            print("Аппарат вернулся в стартовую рамку.")
            return
    raise RuntimeError("Стартовая рамка не найдена.")


def _red_port_center(image):
    h, w = image.shape[:2]
    b, g, r = cv.split(cv.GaussianBlur(image, (5, 5), 0).astype(np.int16))
    mask = np.uint8((r > .8*b) & (r > .94*g) & (r > 43))*255
    mask[:int(.16*h), int(.32*w):int(.68*w)] = 0
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, hierarchy = cv.findContours(mask, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None

    for index in sorted(range(len(contours)), key=lambda i: -cv.contourArea(contours[i])):
        if hierarchy[0, index, 3] != -1:
            continue
        x, y, width, height = cv.boundingRect(contours[index])
        if min(width, height) < .24*h:
            continue
        hole = hierarchy[0, index, 2]
        while hole != -1:
            hx, hy, hw, hh = cv.boundingRect(contours[hole])
            if (.22*width < hw < .63*width and .22*height < hh < .63*height
                    and .68 < hw/hh < 1.47):
                return hx+hw/2, hy+hh/2
            hole = hierarchy[0, hole, 0]
        if (min(x,y,w-x-width,h-y-height) > 2 and .74 < width/height < 1.35
                and cv.contourArea(contours[index]) > .64*width*height):
            return x+width/2, y+height/2
    return None


def _start_frame_center(image):
    h, w = image.shape[:2]
    b, g, r = cv.split(image.astype(np.float32))
    mask = np.uint8((r > .59*g) & (r > .48*b) & (r > 42))
    mask[:int(.135*h)] = 0
    integral = cv.integral(mask)
    expected = .5*.896*h/max(.22, 3.95-boat.get_depth())
    best_score = .24
    center = None
    for size in range(max(23, int(.65*expected)), min(h-4, int(1.35*expected)), 3):
        band = max(3, round(.07*size))
        rows, cols = h-size+1, w-size+1

        def ratio(left, top, right, bottom):
            return (integral[bottom:bottom+rows, right:right+cols]
                    - integral[bottom:bottom+rows, left:left+cols]
                    - integral[top:top+rows, right:right+cols]
                    + integral[top:top+rows, left:left+cols])/((right-left)*(bottom-top))

        sides = np.sort([ratio(band,0,size-band,band),
                         ratio(band,size-band,size-band,size),
                         ratio(0,band,band,size-band),
                         ratio(size-band,band,size,size-band)], axis=0)
        scores = .65*sides[1]+.35*sides[0]-ratio(band,band,size-band,size-band)
        _, score, _, (x, y) = cv.minMaxLoc(scores)
        if score > best_score:
            best_score = score
            center = x+size/2, y+size/2
    return center


def _align_over_target(find_center, depth, target_y, timeout=12):
    deadline = time.monotonic()+timeout
    stable = 0
    last_frame = None
    try:
        while time.monotonic() < deadline:
            target_depth(depth)
            frame = boat.get_image_bottom()
            if frame is None or not frame.size or frame is last_frame:
                continue
            last_frame = frame
            center = find_center(frame)
            if center is None:
                stable = 0
                boat.set_motor_power(0, 0)
                boat.set_motor_power(1, 0)
                boat.set_motor_power(4, 0)
                continue
            h, w = frame.shape[:2]
            dx, dy = center[0]-w/2, center[1]-h*target_y
            forward = -_fine_power(dy, max_p=25) if abs(dy) > 8 else 0
            side = -_fine_power(dx, max_p=25) if abs(dx) > 8 else 0
            yaw = calc_yaw_power(0)
            boat.set_motor_power(0, forward+yaw)
            boat.set_motor_power(1, forward-yaw)
            boat.set_motor_power(4, side)
            stable = stable+1 if not (forward or side or yaw) and abs(boat.get_depth()-depth)<.18 else 0
            if stable >= 4:
                return True
        return False
    finally:
        stop_all_motors()


def _take_plug():
    # После центровки круга под камерой смещаем клешню над его ручкой.
    boat.open_grabber()
    timed_move_with_depth((0, -18), .52, 3.5, hold_yaw_angle=0)
    timed_move_with_depth((0, 0), 2.2, 3.76, hold_yaw_angle=0)
    boat.close_grabber()
    time.sleep(.8)
    timed_move_with_depth((0, 0), 3.4, 2.42, hold_yaw_angle=0)


toch_scene()
toch_buton()
take_cabel()
place_cabel()
return_to_xd1()
try:
    _take_plug()
    place_xd1()
    return_to_xd2()
    _take_plug()
    place_xd2()
    return_to_start()
finally:
    stop_all_motors()



