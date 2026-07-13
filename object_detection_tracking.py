import argparse
import os
import sys
import urllib.request
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_DIR = os.path.join(BASE_DIR, 'yolo')
CONFIG_PATH = os.path.join(YOLO_DIR, 'yolov3-tiny.cfg')
WEIGHTS_PATH = os.path.join(YOLO_DIR, 'yolov3-tiny.weights')
NAMES_PATH = os.path.join(YOLO_DIR, 'coco.names')

YOLO_FILES = {
    'cfg': {
        'url': 'https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg',
        'path': CONFIG_PATH,
    },
    'weights': {
        'url': 'https://pjreddie.com/media/files/yolov3-tiny.weights',
        'path': WEIGHTS_PATH,
    },
    'names': {
        'url': 'https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names',
        'path': NAMES_PATH,
    },
}


def download_file(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return
    print(f'Downloading {os.path.basename(path)}...')
    try:
        urllib.request.urlretrieve(url, path)
        print(f'Saved {path}')
    except Exception as exc:
        print(f'Failed to download {url}: {exc}')
        print('Please download the file manually and place it in the yolo/ directory.')
        sys.exit(1)


def ensure_yolo_files():
    for info in YOLO_FILES.values():
        download_file(info['url'], info['path'])


def load_yolo():
    ensure_yolo_files()
    net = cv2.dnn.readNetFromDarknet(CONFIG_PATH, WEIGHTS_PATH)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    with open(NAMES_PATH, 'r', encoding='utf-8') as f:
        classes = [line.strip() for line in f if line.strip()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    return net, classes, output_layers


def postprocess(frame, outs, conf_threshold, nms_threshold):
    frame_height, frame_width = frame.shape[:2]
    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > conf_threshold:
                center_x = int(detection[0] * frame_width)
                center_y = int(detection[1] * frame_height)
                width = int(detection[2] * frame_width)
                height = int(detection[3] * frame_height)
                left = int(center_x - width / 2)
                top = int(center_y - height / 2)
                boxes.append([left, top, width, height])
                confidences.append(confidence)
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    final_boxes, final_class_ids, final_confidences = [], [], []
    if len(indices) > 0:
        for i in indices.flatten():
            final_boxes.append(boxes[i])
            final_class_ids.append(class_ids[i])
            final_confidences.append(confidences[i])
    return final_boxes, final_class_ids, final_confidences


class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=100):
        self.next_object_id = 0
        self.objects = {}
        self.disappeared = {}
        self.boxes = {}
        self.labels = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    @staticmethod
    def _centroid(box):
        x, y, w, h = box
        return np.array([x + w / 2.0, y + h / 2.0])

    def register(self, box, label):
        self.objects[self.next_object_id] = self._centroid(box)
        self.boxes[self.next_object_id] = box
        self.labels[self.next_object_id] = label
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.boxes[object_id]
        del self.labels[object_id]
        del self.disappeared[object_id]

    def update(self, boxes, labels):
        if len(boxes) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.boxes, self.labels

        input_centroids = [self._centroid(box) for box in boxes]
        if len(self.objects) == 0:
            for box, label in zip(boxes, labels):
                self.register(box, label)
            return self.boxes, self.labels

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())
        D = np.linalg.norm(np.array(object_centroids)[:, None, :] - np.array(input_centroids)[None, :, :], axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows, assigned_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in assigned_rows or col in assigned_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            object_id = object_ids[row]
            self.objects[object_id] = input_centroids[col]
            self.boxes[object_id] = boxes[col]
            self.labels[object_id] = labels[col]
            self.disappeared[object_id] = 0
            assigned_rows.add(row)
            assigned_cols.add(col)

        unmatched_rows = set(range(D.shape[0])) - assigned_rows
        for row in unmatched_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        unmatched_cols = set(range(len(boxes))) - assigned_cols
        for col in unmatched_cols:
            self.register(boxes[col], labels[col])

        return self.boxes, self.labels


def draw_tracks(frame, tracker, classes):
    for object_id, box in tracker.boxes.items():
        x, y, w, h = box
        label = tracker.labels[object_id]
        color = (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f'{label} ID:{object_id}'
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def parse_args():
    parser = argparse.ArgumentParser(description='Real-time object detection and tracking with YOLOv3-tiny')
    parser.add_argument('--source', type=str, default='0', help='Video source: webcam index or file path')
    parser.add_argument('--output', type=str, default=None, help='Optional output video file path')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--nms', type=float, default=0.4, help='Non-max suppression threshold')
    parser.add_argument('--max-disappeared', type=int, default=30, help='Max frames object can disappear before deregistering')
    parser.add_argument('--max-distance', type=int, default=100, help='Max centroid distance for object association')
    return parser.parse_args()


def main():
    args = parse_args()
    source = 0 if args.source == '0' else args.source
    net, classes, output_layers = load_yolo()
    tracker = CentroidTracker(max_disappeared=args.max_disappeared, max_distance=args.max_distance)

    cap = cv2.VideoCapture(int(source) if isinstance(source, str) and source.isdigit() else source)
    if not cap.isOpened():
        print(f'Unable to open video source: {args.source}')
        sys.exit(1)

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        boxes, class_ids, confidences = postprocess(frame, outs, args.conf, args.nms)
        labels = [classes[class_id] for class_id in class_ids]
        tracker.update(boxes, labels)
        draw_tracks(frame, tracker, classes)

        cv2.imshow('Object Detection and Tracking', frame)
        if writer is not None:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
