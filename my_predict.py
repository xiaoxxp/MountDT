import cv2
from ultralytics import RTDETR
from lib.test.parameter.odtrack import parameters
from pmsdnet.role_tracking import ROLES, RoleTracking


def detect_pair(result):
    boxes = {}
    for box in result.boxes:
        role = result.names[int(box.cls.item())]
        if role not in ROLES:
            continue
        if role in boxes:
            return None
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        boxes[role] = [x1, y1, x2 - x1, y2 - y1]
    return boxes if len(boxes) == 2 else None


def demo(detector, params, source):
    video = cv2.VideoCapture(source)
    tracking = None
    try:
        if not video.isOpened():
            raise OSError(source)
        while True:
            ok, frame = video.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if tracking is None:
                boxes = detect_pair(detector.predict(frame, imgsz=640)[0])
                if boxes:
                    tracking = RoleTracking(rgb, boxes, params)
            else:
                boxes = tracking.update(rgb)
            if boxes:
                for role, color in zip(ROLES, [(180, 110, 0), (0, 180, 255)]):
                    x, y, w, h = map(int, boxes[role])
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, role, (x, max(18, y-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("PMFDNet + MCATrack", frame)
            if cv2.waitKey(1) == 27:
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    params = parameters("")  # ODTrack configuration name
    params.checkpoint = ""  # MCATrack checkpoint
    params.search_factor = 4
    params.debug = 0
    detector = RTDETR("")  # PMFDNet checkpoint
    demo(detector, params, "")  # Input video
