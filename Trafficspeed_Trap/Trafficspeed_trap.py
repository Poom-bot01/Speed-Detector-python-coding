import cv2  # OpenCV: อ่าน/เขียนวิดีโอ วาดกรอบ และแปลงมุมมองภาพ
import csv  # ใช้เขียนผลความเร็วลงไฟล์ .csv
import math  # ใช้ math.hypot คำนวณระยะทางแบบพีทาโกรัส
import numpy as np  # จัดการอาร์เรย์ตัวเลข และหาค่าเฉลี่ย
from collections import defaultdict, deque  # defaultdict = dict ที่สร้างค่าเริ่มต้นเอง, deque = คิวที่จำกัดความยาวได้
from ultralytics import YOLO  # โมเดล YOLO สำหรับตรวจจับและติดตามรถ

VIDEO_IN = "input.mp4"  # ไฟล์วิดีโอต้นฉบับที่จะอ่าน
VIDEO_OUT = "output.mp4"  # ไฟล์วิดีโอผลลัพธ์ที่มีกรอบและความเร็ว
LOG_CSV = "speed_log.csv"  # ไฟล์บันทึกความเร็วเฉลี่ย/สูงสุดของรถแต่ละคัน

MODEL_PATH = "yolov8n.pt"  # โมเดล YOLOv8 ขนาดเล็ก (n = nano) ถ้าไม่มีจะดาวน์โหลดเองตอนรันครั้งแรก

VEHICLE_CLASS = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}  # รหัสคลาสของชุดข้อมูล COCO ที่นับเป็นยานพาหนะ

LANE_WIDTH_M = 3.75  # ความกว้างเลนมาตรฐาน (เมตร)
NUM_LANES_LEFT = 5  # จำนวนเลนของถนนฝั่งซ้ายในภาพ
NUM_LANES_RIGHT = 3  # จำนวนเลนของถนนฝั่งขวาในภาพ
ROAD_WIDTH_L_M = LANE_WIDTH_M * NUM_LANES_LEFT  # ความกว้างถนนฝั่งซ้ายทั้งหมด = 18.75 ม.
ROAD_WIDTH_R_M = LANE_WIDTH_M * NUM_LANES_RIGHT  # ความกว้างถนนฝั่งขวาทั้งหมด = 11.25 ม.

BEV_SCALE = 18  # มาตราส่วนภาพมุมสูง (Bird's-Eye View): 1 เมตร = 18 พิกเซล

VISIBLE_LENGTH_M = 70  # ความยาวถนนที่มองเห็นในภาพ (เมตร) ตั้งแต่ขอบล่างถึงจุดไกลสุดของกรอบ SRC_ROAD

SRC_ROAD_L = np.float32([  # 4 มุมของถนนฝั่งซ้ายในภาพจริง (พิกัดพิกเซล x, y) ต้องวัดใหม่ตามมุมกล้อง
    [155, 415],  # มุมบนซ้าย (ไกลกล้อง)
    [600, 395],  # มุมบนขวา (ไกลกล้อง)
    [845, 1079],  # มุมล่างขวา (ใกล้กล้อง)
    [0, 1079],  # มุมล่างซ้าย (ใกล้กล้อง)
])  # ลำดับมุมต้องตรงกับ dst ใน build_bev_transform: บนซ้าย, บนขวา, ล่างขวา, ล่างซ้าย

SRC_ROAD_R = np.float32([  # 4 มุมของถนนฝั่งขวาในภาพจริง ลำดับเดียวกับฝั่งซ้าย
    [845, 395],  # มุมบนซ้าย
    [1140, 395],  # มุมบนขวา
    [1220, 1079],  # มุมล่างขวา
    [900, 1079],  # มุมล่างซ้าย
])  # ปิดอาร์เรย์พิกัดฝั่งขวา

MIN_TRACK_FRAMES = 8  # ต้องติดตามรถได้อย่างน้อย 8 เฟรมก่อนจึงแสดงความเร็ว (กันค่ากระโดดช่วงแรก)
HISTORY_LEN = 25  # จำนวนเฟรมย้อนหลังที่ใช้คำนวณและเฉลี่ยความเร็ว
MAX_PLAUSIBLE_KPH = 200  # ความเร็วเกินนี้ถือว่าผิดพลาด ไม่นำมาใช้
MIN_PLAUSIBLE_KPH = 2  # ความเร็วต่ำกว่านี้ถือว่าจอดนิ่ง/สัญญาณรบกวน ไม่นำมาใช้

SPEED_GREEN = 60  # ต่ำกว่า 60 กม./ชม. = สีเขียว
SPEED_YELLOW = 100  # 60–100 กม./ชม. = สีเหลือง, เกิน 100 = สีแดง

COLOR_GREEN = (0, 220, 0)  # สีเขียว (OpenCV ใช้ลำดับ B, G, R)
COLOR_YELLOW = (0, 200, 255)  # สีเหลือง/ส้ม ในรูปแบบ BGR
COLOR_RED = (0, 50, 255)  # สีแดง ในรูปแบบ BGR
COLOR_GREY = (180, 180, 180)  # สีเทา ใช้กับรถที่ยังไม่มีความเร็วที่เชื่อถือได้


def build_bev_transform(src_pts, road_width_m, visible_len_m, scale):  # สร้างเมทริกซ์แปลงภาพถนนเอียงให้เป็นภาพมองจากด้านบน

    bev_w = int(road_width_m * scale)  # ความกว้างภาพมุมสูง (พิกเซล) = ความกว้างถนน × มาตราส่วน
    bev_h = int(visible_len_m * scale)  # ความสูงภาพมุมสูง (พิกเซล) = ความยาวถนน × มาตราส่วน
    dst = np.float32([  # 4 มุมปลายทางเป็นสี่เหลี่ยมผืนผ้าตรง ๆ
        [0, 0],  # บนซ้าย
        [bev_w, 0],  # บนขวา
        [bev_w, bev_h],  # ล่างขวา
        [0, bev_h],  # ล่างซ้าย
    ])  # ปิดอาร์เรย์มุมปลายทาง
    M = cv2.getPerspectiveTransform(src_pts, dst)  # เมทริกซ์ 3x3 แปลงจากภาพกล้อง -> ภาพมุมสูง
    Minv = cv2.getPerspectiveTransform(dst, src_pts)  # เมทริกซ์ย้อนกลับ ภาพมุมสูง -> ภาพกล้อง (ตอนนี้ยังไม่ได้ใช้)
    return M, Minv, bev_w, bev_h  # ส่งเมทริกซ์และขนาดภาพมุมสูงกลับไป


def to_bev(M, pt):  # แปลงจุดเดียวจากภาพกล้องไปเป็นพิกัดภาพมุมสูง

    p = np.float32([[[pt[0], pt[1]]]])  # จัดรูปจุดให้เป็นอาร์เรย์ 3 มิติตามที่ perspectiveTransform ต้องการ
    t = cv2.perspectiveTransform(p, M)  # คูณจุดด้วยเมทริกซ์ M เพื่อแปลงมุมมอง
    return float(t[0, 0, 0]), float(t[0, 0, 1])  # คืนค่า (x, y) ในภาพมุมสูง


def bev_dist_to_metres(dx_px, dy_px, scale):  # แปลงระยะทางพิกเซลในภาพมุมสูงเป็นเมตร
    return math.hypot(dx_px, dy_px) / scale  # ระยะตรง = √(dx² + dy²) แล้วหารด้วยพิกเซลต่อเมตร


def speed_color(kph):  # เลือกสีกรอบตามความเร็ว

    if kph < SPEED_GREEN:  # ถ้าช้ากว่า 60
        return COLOR_GREEN  # ใช้สีเขียว
    elif kph < SPEED_YELLOW:  # ถ้าอยู่ระหว่าง 60–100
        return COLOR_YELLOW  # ใช้สีเหลือง
    else:  # ถ้าเร็ว 100 ขึ้นไป
        return COLOR_RED  # ใช้สีแดง


def draw_label(frame, text, pos, color, font_scale=0.6, thickness=2):  # วาดข้อความพร้อมพื้นหลังทึบให้อ่านง่าย

    x, y = int(pos[0]), int(pos[1])  # แปลงตำแหน่งเป็นจำนวนเต็ม (OpenCV ต้องการ int)
    (tw, th), baseline = cv2.getTextSize(  # วัดขนาดข้อความ: กว้าง tw, สูง th, ส่วนที่ห้อยใต้เส้น baseline
        text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness
    )  # ปิดการเรียก getTextSize
    pad = 4  # ระยะขอบรอบข้อความ (พิกเซล)
    cv2.rectangle(frame,  # วาดสี่เหลี่ยมทึบเป็นพื้นหลังข้อความ
                  (x - pad, y - th - pad),  # มุมบนซ้ายของพื้นหลัง
                  (x + tw + pad, y + baseline + pad),  # มุมล่างขวาของพื้นหลัง
                  (20, 20, 20), -1)  # สีเกือบดำ, -1 = ระบายทึบ
    cv2.putText(frame, text, (x, y),  # เขียนข้อความทับพื้นหลัง
                cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness,  # ฟอนต์ ขนาด สี ความหนา
                cv2.LINE_AA)  # LINE_AA = ขอบตัวอักษรเรียบ (anti-aliasing)


def draw_legend(frame, height):  # วาดคำอธิบายสีไว้มุมซ้ายล่างของภาพ

    for i, (label, colour) in enumerate([  # วนทีละรายการ: i = ลำดับ, label = ข้อความ, colour = สี
        (f"< {SPEED_GREEN} km/h", COLOR_GREEN),  # รายการที่ 1: ต่ำกว่า 60 = เขียว
        (f"{SPEED_GREEN}-{SPEED_YELLOW} km/h", COLOR_YELLOW),  # รายการที่ 2: 60–100 = เหลือง
        (f"> {SPEED_YELLOW} km/h", COLOR_RED),  # รายการที่ 3: เกิน 100 = แดง
    ]):  # ปิดรายการคำอธิบายสี
        y_leg = height - 80 + i * 26  # ตำแหน่งแนวตั้งของแต่ละบรรทัด ห่างกัน 26 พิกเซล
        cv2.rectangle(frame, (12, y_leg - 14), (32, y_leg + 4), colour, -1)  # วาดสี่เหลี่ยมสีเล็ก ๆ
        cv2.putText(frame, label, (38, y_leg), cv2.FONT_HERSHEY_DUPLEX,  # เขียนข้อความข้างสี่เหลี่ยมสี
                    0.55, (230, 230, 230), 1, cv2.LINE_AA)  # ขนาด 0.55 สีขาวอมเทา ความหนา 1


def main():  # ฟังก์ชันหลัก: อ่านวิดีโอ -> ตรวจจับรถ -> คำนวณความเร็ว -> เขียนผล
    cap = cv2.VideoCapture(VIDEO_IN)  # เปิดไฟล์วิดีโออินพุต
    if not cap.isOpened():  # ถ้าเปิดไม่ได้ (ไม่มีไฟล์/ไฟล์เสีย)
        raise FileNotFoundError(f"Cannot open '{VIDEO_IN}'!")  # หยุดโปรแกรมพร้อมแจ้งข้อผิดพลาด

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # อ่านจำนวนเฟรมต่อวินาที ถ้าอ่านไม่ได้ใช้ 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # ความกว้างภาพ (พิกเซล)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # ความสูงภาพ (พิกเซล)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # จำนวนเฟรมทั้งหมดในวิดีโอ

    print(f"Video: {width}x{height} @ {fps:.1f} fps | {total} frames "  # แสดงข้อมูลวิดีโอ
          f"({total / fps:.1f} s)")  # พร้อมความยาวเป็นวินาที

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # เลือกตัวเข้ารหัสวิดีโอแบบ mp4v
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (width, height))  # สร้างตัวเขียนวิดีโอผลลัพธ์ ขนาดและ fps เท่าต้นฉบับ

    ML, MLinv, bev_wL, bev_hL = build_bev_transform(  # สร้างเมทริกซ์แปลงมุมมองของถนนฝั่งซ้าย
        SRC_ROAD_L, ROAD_WIDTH_L_M, VISIBLE_LENGTH_M, BEV_SCALE)  # ใช้พิกัด ความกว้าง ความยาว และมาตราส่วนของฝั่งซ้าย
    MR, MRinv, bev_wR, bev_hR = build_bev_transform(  # สร้างเมทริกซ์แปลงมุมมองของถนนฝั่งขวา
        SRC_ROAD_R, ROAD_WIDTH_R_M, VISIBLE_LENGTH_M, BEV_SCALE)  # ใช้พิกัด ความกว้าง ความยาว และมาตราส่วนของฝั่งขวา

    model = YOLO(MODEL_PATH)  # โหลดโมเดล YOLO
    print(f"Model loaded: {MODEL_PATH}")  # แจ้งว่าโหลดโมเดลเสร็จ

    bev_history = defaultdict(lambda: deque(maxlen=HISTORY_LEN + 1))  # ตำแหน่งย้อนหลังของรถแต่ละคัน (x, y, เฟรม) ในภาพมุมสูง
    speed_smooth = defaultdict(lambda: deque(maxlen=HISTORY_LEN))  # ความเร็วดิบย้อนหลัง ใช้หาค่าเฉลี่ยให้ตัวเลขนิ่ง
    track_frames = defaultdict(int)  # นับว่ารถแต่ละคันถูกติดตามมาแล้วกี่เฟรม
    track_class = {}  # ชนิดของรถแต่ละคัน (Car/Bus/...)
    track_max_kph = defaultdict(float)  # ความเร็วสูงสุดของรถแต่ละคัน
    track_kph_sum = defaultdict(float)  # ผลรวมความเร็ว ใช้หาค่าเฉลี่ยตอนท้าย
    track_kph_cnt = defaultdict(int)  # จำนวนครั้งที่วัดความเร็วได้ ใช้หาค่าเฉลี่ยตอนท้าย

    frame_idx = 0  # ตัวนับเฟรมปัจจุบัน
    dt = 1.0 / fps  # เวลาระหว่างเฟรม (วินาที) เช่น 30 fps = 0.033 วินาที
    print("Processing frames...")  # แจ้งว่าเริ่มประมวลผล

    while True:  # วนอ่านทีละเฟรมจนจบวิดีโอ
        ret, frame = cap.read()  # อ่านเฟรมถัดไป: ret = อ่านสำเร็จไหม, frame = ภาพ
        if not ret:  # ถ้าอ่านไม่ได้ แปลว่าวิดีโอจบแล้ว
            break  # ออกจากลูป

        frame_idx += 1  # เพิ่มตัวนับเฟรม
        if frame_idx % 30 == 0 and total > 0:  # ทุก 30 เฟรม (และรู้จำนวนเฟรมทั้งหมด)
            pct = frame_idx / total * 100  # คำนวณเปอร์เซ็นต์ความคืบหน้า
            print(f"  {frame_idx}/{total} frames ({pct:.0f}%)")  # แสดงความคืบหน้า

        results = model.track(  # ให้ YOLO ตรวจจับรถและติดตามข้ามเฟรม
            frame,  # ภาพเฟรมปัจจุบัน
            persist=True,  # จำการติดตามจากเฟรมก่อน เพื่อให้รถคันเดิมได้ ID เดิม
            tracker="bytetrack.yaml",  # ใช้อัลกอริทึมติดตาม ByteTrack (ต้องมีแพ็กเกจ lap)
            classes=list(VEHICLE_CLASS.keys()),  # ตรวจจับเฉพาะคลาสยานพาหนะ [2, 3, 5, 7]
            imgsz=1280,  # ย่อ/ขยายภาพเป็น 1280 ก่อนตรวจจับ (ใหญ่ = แม่นขึ้นแต่ช้าลง)
            conf=0.45,  # ความมั่นใจขั้นต่ำ 45% ถึงจะนับว่าเจอรถ
            iou=0.50,  # เกณฑ์ตัดกรอบที่ซ้อนกันเกิน 50% ออก
            verbose=False,  # ไม่พิมพ์ข้อความของ YOLO ทุกเฟรม
        )  # ปิดการเรียก model.track

        if results[0].boxes is None or results[0].boxes.id is None:  # ถ้าเฟรมนี้ไม่เจอรถ หรือยังไม่มี ID ติดตาม
            draw_legend(frame, height)  # ยังวาดคำอธิบายสี
            out.write(frame)  # เขียนเฟรมลงวิดีโอผลลัพธ์
            continue  # ข้ามไปเฟรมถัดไป

        boxes = results[0].boxes.xyxy.cpu().numpy()  # พิกัดกรอบ [x1, y1, x2, y2] ของรถทุกคัน
        ids = results[0].boxes.id.cpu().numpy()  # ID ติดตามของรถแต่ละคัน
        clss = results[0].boxes.cls.cpu().numpy()  # รหัสคลาสของรถแต่ละคัน
        confs = results[0].boxes.conf.cpu().numpy()  # ค่าความมั่นใจของแต่ละกรอบ (ตอนนี้ยังไม่ได้ใช้)

        for box, tid, cls_id, conf in zip(boxes, ids, clss, confs):  # วนทีละคันในเฟรมนี้
            tid = int(tid)  # แปลง ID เป็นจำนวนเต็ม
            cls_id = int(cls_id)  # แปลงรหัสคลาสเป็นจำนวนเต็ม
            cls_name = VEHICLE_CLASS.get(cls_id, "Vehicle")  # แปลงรหัสคลาสเป็นชื่อ เช่น 2 -> "Car"
            track_class[tid] = cls_name  # จำชนิดรถของ ID นี้
            track_frames[tid] += 1  # นับเฟรมที่ติดตาม ID นี้ได้เพิ่มอีก 1

            x1, y1, x2, y2 = box  # แยกพิกัดกรอบ: (x1, y1) มุมบนซ้าย, (x2, y2) มุมล่างขวา

            cx = (x1 + x2) / 2  # จุดกึ่งกลางแนวนอนของกรอบ
            bottom_y = y2  # ขอบล่างของกรอบ = จุดที่ล้อแตะพื้น ใช้วัดตำแหน่งบนถนน

            use_left = cx < (width / 2 + 80)  # ถ้ารถอยู่ซ้ายของกึ่งกลางภาพ (+80 พิกเซล) ถือว่าอยู่ถนนฝั่งซ้าย
            M_use = ML if use_left else MR  # เลือกเมทริกซ์ของถนนฝั่งที่รถอยู่
            scale = BEV_SCALE  # มาตราส่วนพิกเซลต่อเมตร (ทั้งสองฝั่งเท่ากัน)

            bx, by = to_bev(M_use, (cx, bottom_y))  # แปลงจุดล้อรถเป็นพิกัดในภาพมุมสูง
            bev_history[tid].append((bx, by, frame_idx))  # บันทึกตำแหน่งนี้พร้อมหมายเลขเฟรม

            kph = None  # ค่าเริ่มต้น: ยังไม่มีความเร็ว
            if len(bev_history[tid]) >= 2:  # ต้องมีอย่างน้อย 2 ตำแหน่งจึงคำนวณความเร็วได้
                bx0, by0, fi0 = bev_history[tid][0]  # ตำแหน่งเก่าสุดในประวัติ
                bx1, by1, fi1 = bev_history[tid][-1]  # ตำแหน่งล่าสุด
                n_frames = fi1 - fi0  # จำนวนเฟรมที่ผ่านไประหว่างสองตำแหน่ง
                if n_frames > 0:  # กันการหารด้วยศูนย์
                    dist_m = bev_dist_to_metres(bx1 - bx0, by1 - by0, scale)  # ระยะทางที่รถเคลื่อนที่ (เมตร)
                    elapsed_s = n_frames * dt  # เวลาที่ใช้ (วินาที)
                    raw_kph = (dist_m / elapsed_s) * 3.6  # ความเร็ว = ระยะ/เวลา เป็น ม./วินาที × 3.6 = กม./ชม.

                    if MIN_PLAUSIBLE_KPH < raw_kph < MAX_PLAUSIBLE_KPH:  # ใช้เฉพาะความเร็วที่สมเหตุสมผล (2–200)
                        speed_smooth[tid].append(raw_kph)  # เก็บความเร็วดิบไว้เฉลี่ย
                        kph = float(np.mean(speed_smooth[tid]))  # ความเร็วที่แสดง = ค่าเฉลี่ยย้อนหลัง (ตัวเลขนิ่งขึ้น)
                        track_kph_sum[tid] += kph  # สะสมไว้หาค่าเฉลี่ยรวมตอนท้าย
                        track_kph_cnt[tid] += 1  # นับจำนวนครั้งที่วัดได้
                        track_max_kph[tid] = max(track_max_kph[tid], kph)  # อัปเดตความเร็วสูงสุด

            show_speed = (kph is not None and track_frames[tid] >= MIN_TRACK_FRAMES)  # แสดงความเร็วเมื่อมีค่าและติดตามนานพอแล้ว
            color = speed_color(kph) if show_speed else COLOR_GREY  # เลือกสีตามความเร็ว ถ้ายังไม่แสดงใช้สีเทา

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)  # วาดกรอบรอบรถ ความหนา 2

            if show_speed:  # ถ้ามีความเร็วที่เชื่อถือได้
                label = f"{cls_name} ({kph:.0f} km/h)"  # ข้อความ เช่น "Car (85 km/h)"
            else:  # ถ้ายังไม่มี
                label = cls_name  # แสดงแค่ชนิดรถ

            draw_label(frame, label, (x1, y1 - 6), color)  # เขียนข้อความเหนือกรอบ 6 พิกเซล

            if show_speed:  # วาดแถบความเร็วใต้กรอบ
                bar_max = SPEED_YELLOW  # แถบเต็มที่ 100 กม./ชม.
                bar_frac = min(kph / bar_max, 1.0)  # สัดส่วนความยาวแถบ (ไม่เกิน 100%)
                bar_len = int((x2 - x1) * bar_frac)  # ความยาวแถบเป็นพิกเซล เทียบกับความกว้างกรอบ
                bar_y = int(y2) + 4  # วางแถบต่ำกว่าขอบล่างกรอบ 4 พิกเซล
                cv2.rectangle(frame,  # วาดแถบสี่เหลี่ยมทึบ
                              (int(x1), bar_y),  # มุมบนซ้ายของแถบ
                              (int(x1) + bar_len, bar_y + 5),  # มุมล่างขวาของแถบ (สูง 5 พิกเซล)
                              color, -1)  # สีเดียวกับกรอบ ระบายทึบ

        draw_legend(frame, height)  # วาดคำอธิบายสีบนเฟรม
        out.write(frame)  # เขียนเฟรมที่วาดเสร็จลงวิดีโอผลลัพธ์

    cap.release()  # ปิดไฟล์วิดีโออินพุต
    out.release()  # ปิดและบันทึกไฟล์วิดีโอผลลัพธ์
    print(f"\nDone! Output saved -> {VIDEO_OUT}")  # แจ้งว่าเสร็จแล้ว

    with open(LOG_CSV, "w", newline="") as f:  # เปิดไฟล์ CSV เพื่อเขียน (newline="" กันบรรทัดว่างซ้อนบน Windows)
        writer = csv.writer(f)  # สร้างตัวเขียน CSV
        writer.writerow(["track_id", "class", "frames_tracked", "avg_kph", "max_kph"])  # เขียนหัวตาราง
        for tid in sorted(track_frames):  # วนรถทุกคันเรียงตาม ID
            if track_kph_cnt[tid] == 0:  # ถ้ารถคันนี้ไม่เคยวัดความเร็วได้
                continue  # ข้ามไป ไม่บันทึก
            avg_kph = track_kph_sum[tid] / track_kph_cnt[tid]  # ความเร็วเฉลี่ยตลอดช่วงที่ติดตาม
            writer.writerow([  # เขียนข้อมูลรถ 1 แถว
                tid, track_class.get(tid, "Unknown"), track_frames[tid],  # ID, ชนิดรถ, จำนวนเฟรมที่ติดตาม
                round(avg_kph, 1), round(track_max_kph[tid], 1),  # ความเร็วเฉลี่ยและสูงสุด (ทศนิยม 1 ตำแหน่ง)
            ])  # ปิดแถวข้อมูล
    print(f"Speed log saved -> {LOG_CSV}")  # แจ้งว่าบันทึก CSV แล้ว


if __name__ == "__main__":  # ทำงานเฉพาะเมื่อรันไฟล์นี้โดยตรง (ไม่ใช่ถูก import)
    main()  # เรียกฟังก์ชันหลัก
