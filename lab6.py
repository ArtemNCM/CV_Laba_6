'''
Ідентифікація динамічних об'єктів у відеопотоці ієрархічними методами:
відеопотік - перехрестя міста (статична камера, 81 с, 1280x720, 60 кадрів/с).

Група вимог 1 - ідентифікація автівок; група вимог 2 - ідентифікація людей.

Ієрархія ідентифікації (від грубого до точного, як у каскадах Хаара):
1. Рівень руху: модель фону MOG2 -> маска руху -> області руху (кандидати);
2. Рівень нейромережі: MobileNet-SSD (навчена модель, переведена в ONNX) на всьому кадрі;
3. Рівень уточнення: повторна ідентифікація SSD у збільшених вікнах областей руху,
   де об'єкт не знайдено (дрібні, далекі об'єкти);
4. Ієрархічна класифікація: група (транспорт / людина) -> клас (легковий, автобус,
   трамвай, мотоцикл / пішохід, велосипедист) -> стан (рух / стоїть);
5. Супровід об'єктів між кадрами (IoU) та підрахунок унікальних об'єктів.

Package                  Version
------------------------ -----------
numpy                    2.5.4
opencv-contrib-python    5.1.0.95
matplotlib               3.11.2

'''

import os
import time
import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

# класи навченої мережі MobileNet-SSD (з Real_time_object_detection.py)
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

# ієрархія класів: клас SSD -> (група, клас українською)
HIERARCHY = {'car': ('транспорт', 'легковий'), 'bus': ('транспорт', 'автобус'),
             'train': ('транспорт', 'трамвай'), 'motorbike': ('транспорт', 'мотоцикл'),
             'person': ('людина', 'пішохід'), 'bicycle': ('велосипед', 'велосипед')}
COLORS = {'легковий': (0, 0, 255), 'автобус': (0, 140, 255), 'трамвай': (255, 0, 255),
          'мотоцикл': (255, 255, 0), 'пішохід': (0, 220, 0), 'велосипедист': (255, 128, 0)}
LATIN = {'легковий': 'car', 'автобус': 'bus', 'трамвай': 'tram', 'мотоцикл': 'motorbike',
         'пішохід': 'pedestrian', 'велосипедист': 'cyclist', 'рух': 'moving', 'стоїть': 'static'}

WIDTH = 960             # ширина кадру обробки
STEP = 3                # обробляється кожен 3-й кадр (60 -> 20 кадрів/с)
CONFIDENCE = 0.3        # поріг валідності ідентифікації SSD
MOTION = 0.15           # частка пікселів руху в рамці для стану "рух"
SNAPSHOTS = (3, 31, 59)  # секунди відео для збереження кадрів у results
ZONE = 200              # зона контролю (проїжджа частина, перехід): нижній край об'єкта нижче y = 200

'''
Показ вікна matplotlib зі збереженням у results: ENTER (або хрестик) - наступне вікно
'''

def show_figure (filename):

    fig = plt.gcf()
    fig.canvas.mpl_connect('key_press_event', lambda event: plt.close(fig) if event.key == 'enter' else None)
    plt.savefig('results/' + filename, dpi=100, bbox_inches='tight')
    plt.show()

    return

'''
Завантаження нейромережі MobileNet-SSD з навченими вагами.
OpenCV 5 не читає Caffe (readNetFromCaffe видалено) - модель переведена в ONNX
скриптом caffe_to_onnx.py (виконується автоматично, якщо файлу .onnx ще немає)
'''

def load_network ():

    onnxfile = 'models/MobileNetSSD_deploy.onnx'
    if not os.path.exists(onnxfile):
        from caffe_to_onnx import caffe_to_onnx
        caffe_to_onnx('models/MobileNetSSD_deploy.prototxt.txt', 'models/MobileNetSSD_deploy.caffemodel', onnxfile)
    net = cv.dnn.readNetFromONNX(onnxfile)

    return net

'''
DetectionOutput SSD (замість шару Caffe): декодування рамок відносно якірних (prior) рамок
cx = v0 * l0 * pw + pcx,  cy = v1 * l1 * ph + pcy,  w = pw * exp(v2 * l2),  h = ph * exp(v3 * l3)
та придушення не-максимумів (NMS) для кожного класу.
Результат - у форматі Caffe / Real_time_object_detection.py: [1, 1, N, 7] =
[номер зображення, клас, ймовірність, x1, y1, x2, y2] (координати 0...1)
'''

def ssd_detection_output (loc, conf, priors, threshold=0.25, nms=0.45, top_k=100):

    loc = loc.reshape(-1, 4)
    conf = conf.reshape(-1, len(CLASSES))
    prior, variance = priors[0, 0].reshape(-1, 4), priors[0, 1].reshape(-1, 4)

    pw, ph = prior[:, 2] - prior[:, 0], prior[:, 3] - prior[:, 1]
    pcx, pcy = (prior[:, 0] + prior[:, 2]) / 2, (prior[:, 1] + prior[:, 3]) / 2
    cx = variance[:, 0] * loc[:, 0] * pw + pcx
    cy = variance[:, 1] * loc[:, 1] * ph + pcy
    w = np.exp(variance[:, 2] * loc[:, 2]) * pw
    h = np.exp(variance[:, 3] * loc[:, 3]) * ph
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    detections = []
    for c in range(1, len(CLASSES)):        # клас 0 - фон
        idx = np.where(conf[:, c] > threshold)[0]
        if len(idx) == 0:
            continue
        rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes[idx]]
        keep = cv.dnn.NMSBoxes(rects, conf[idx, c].tolist(), threshold, nms, top_k=top_k)
        for i in np.array(keep).ravel():
            detections.append([0, c, conf[idx[i], c], *boxes[idx[i]]])
    detections.sort(key=lambda d: -d[2])

    return np.array(detections[:top_k], dtype=np.float32).reshape(1, 1, -1, 7)

'''
Ідентифікація об'єктів нейромережею SSD на зображенні (кадрі або вікні кадру).
У exmpl blobFromImage(..., 127.5) віднімає середнє лише з каналу B
(Scalar(127.5) = (127.5, 0, 0)); правильно - (127.5, 127.5, 127.5) для всіх каналів
'''

def ssd_identification (net, image, confidence=CONFIDENCE, exmpl_blob=False):

    (h, w) = image.shape[:2]
    mean = 127.5 if exmpl_blob else (127.5, 127.5, 127.5)
    blob = cv.dnn.blobFromImage(cv.resize(image, (300, 300)), 0.007843, (300, 300), mean)
    net.setInput(blob)
    loc, conf, priors = net.forward(['mbox_loc', 'mbox_conf_flatten', 'mbox_priorbox'])
    detections = ssd_detection_output(loc, conf, priors)

    objects = []
    for i in np.arange(0, detections.shape[2]):
        p = detections[0, 0, i, 2]
        if p > confidence:
            idx = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = np.clip(box, 0, [w, h, w, h]).astype('int')
            if CLASSES[idx] in HIERARCHY and endX > startX and endY > startY:
                objects.append([CLASSES[idx], float(p), (startX, startY, endX, endY)])

    return objects

'''
Рівень 1 ієрархії: виділення рухомих областей. Модель фону - суміш гаусіан MOG2:
піксель належить фону, якщо його значення в межах k*sigma однієї з гаусіан моделі.
Тіні (значення 127) відкидаються, маска очищується морфологією
'''

def motion_detection (subtractor, frame, learning=-1):

    mask = subtractor.apply(cv.GaussianBlur(frame, (5, 5), 0), learningRate=learning)
    mask = np.where(mask == 255, 255, 0).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)), iterations=2)

    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    regions = []
    for c in cnts:
        if cv.contourArea(c) > 150:
            x, y, w, h = cv.boundingRect(c)
            regions.append((x, y, x + w, y + h))

    return mask, regions

'''
Модель фону навчається заздалегідь за кадрами з усього відео,
щоб об'єкти першого кадру не залишали "привидів" у масці руху
'''

def background_model (filename, n=120):

    subtractor = cv.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=True)
    cap = cv.VideoCapture(filename)
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    for k in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv.CAP_PROP_POS_FRAMES, k)
        ret, frame = cap.read()
        if ret:
            motion_detection(subtractor, frame_preparation(frame), learning=0.02)
    cap.release()

    return subtractor

'''
Підготовка кадру: зміна розміру з інтерполяцією INTER_AREA
'''

def frame_preparation (frame):

    scale = WIDTH / frame.shape[1]

    return cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

def iou (a, b):

    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter

    return inter / union if union > 0 else 0

def inside (point, box):

    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

'''
Рівень 3 ієрархії: уточнення в областях руху. На всьому кадрі (960 -> 300 пікселів входу мережі)
близькі люди зливаються в одну рамку, а далекі об'єкти занадто дрібні; вікно навколо області руху
збільшується до 300x300 - об'єкти стають у 2-3 рази більшими.
Злиття рівнів: рамка кадру всередині вікна замінюється рамками вікна (точніший рівень);
обрізані вікном частини великих об'єктів відкидаються; рамка, що містить
кілька менших рамок того ж класу, - група, вона замінюється окремими об'єктами; дублікати - NMS
'''

def intersection_share (a, b):

    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])

    return max(0, x2 - x1) * max(0, y2 - y1) / max(1, (a[2] - a[0]) * (a[3] - a[1]))

def roi_refinement (net, frame, regions, objects, max_windows=4, min_side=270):

    (H, W) = frame.shape[:2]
    windows, found = [], []
    for r in sorted(regions, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1])):
        cx, cy = (r[0] + r[2]) // 2, (r[1] + r[3]) // 2
        if len(windows) == max_windows or any(inside((cx, cy), w) for w in windows):
            continue
        side = int(min(max(min_side, 1.3 * max(r[2] - r[0], r[3] - r[1])), H))
        x0, y0 = int(np.clip(cx - side // 2, 0, W - side)), int(np.clip(cy - side // 2, 0, H - side))
        window = (x0, y0, x0 + side, y0 + side)
        windows.append(window)
        for name, p, (x1, y1, x2, y2) in ssd_identification(net, frame[y0:y0 + side, x0:x0 + side]):
            found.append([name, p, (x1 + x0, y1 + y0, x2 + x0, y2 + y0), window])

    # A: рамка кадру, що лежить у вікні, замінюється рамками вікна (вища роздільна здатність);
    #    обрізані вікном частини великого об'єкта (автобус, трамвай) відкидаються
    candidates = [o + [None] for o in objects
                  if not any(f[0] == o[0] and intersection_share(o[2], f[3]) > 0.8
                             and (intersection_share(f[2], o[2]) > 0.5 or iou(f[2], o[2]) > 0.3) for f in found)]
    for f in found:
        if not any(o[0] == f[0] and intersection_share(f[2], o[2]) > 0.7 and intersection_share(o[2], f[3]) < 0.8
                   for o in objects):
            candidates.append(f)

    # B: рамка, що містить кілька менших рамок того ж класу, - група об'єктів, а не один об'єкт
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    groups = [c for c in candidates
              if sum(d is not c and d[0] == c[0] and area(d[2]) < 0.7 * area(c[2]) and intersection_share(d[2], c[2]) > 0.7
                     for d in candidates) >= 2]
    candidates = [c for c in candidates if not any(c is g for g in groups)]

    # C: придушення дублікатів з кадру та сусідніх вікон (у межах групи: car / bus / train - транспорт)
    merged = []
    same = lambda a, b: HIERARCHY[a][0] == HIERARCHY[b][0]
    for c in sorted(candidates, key=lambda c: -c[1]):
        if not any(same(m[0], c[0]) and (iou(m[2], c[2]) > 0.45 or intersection_share(c[2], m[2]) > 0.7
                                     or intersection_share(m[2], c[2]) > 0.7) for m in merged):
            merged.append(c[:3])

    return merged, windows

'''
Рівні 2 та 4 ієрархії: група -> клас -> стан.
Людина на двоколісному (велосипед або "мотоцикл" мережі, з яким перетинається її рамка) -
велосипедист, сам двоколісний під людиною окремим об'єктом не вважається;
стан "рух" - якщо в рамці достатня частка пікселів маски руху
'''

def hierarchical_classification (objects, mask):

    people = [o[2] for o in objects if o[0] == 'person']
    wheels = [o[2] for o in objects if o[0] in ('bicycle', 'motorbike')]
    result = []
    for name, p, box in objects:
        group, cls = HIERARCHY[name]
        if group == 'велосипед' or (name == 'motorbike' and any(intersection_share(box, b) > 0.2 for b in people)):
            continue
        if cls == 'пішохід' and any(intersection_share(b, box) > 0.2 for b in wheels):
            cls = 'велосипедист'
        x1, y1, x2, y2 = box
        moving = np.count_nonzero(mask[y1:y2, x1:x2]) / max(1, (x2 - x1) * (y2 - y1))
        result.append({'group': group, 'class': cls, 'p': p, 'box': box,
                       'state': 'рух' if moving > MOTION else 'стоїть'})

    return result

'''
Супровід об'єктів між кадрами з прогнозом руху (модель сталої швидкості):
центр треку на кадрі n прогнозується як c + v * (n - n_last); рамка зіставляється з активним
треком тієї ж групи, якщо IoU з прогнозованою рамкою > 0.2 або центр ближче за половину розміру
об'єкта (рамка "стрибає" при перекритті стовпом). Трек, втрачений довше за max_lost секунд,
закривається. Унікальний об'єкт - трек з 5 і більше ідентифікацій, з них щонайменше 3 - у зоні контролю;
клас треку - найчастіший клас за всі кадри (голосування)
'''

def tracking (tracks, objects, frame_no, next_id, fps, max_lost=0.5):

    center = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    active = {tid: t for tid, t in tracks.items() if frame_no - t['last'] <= max_lost * fps}
    for o in sorted(objects, key=lambda o: -o['p']):
        best, best_score = None, 1.0
        for tid, t in active.items():
            if t['group'] != o['group'] or t['last'] == frame_no:
                continue
            shift = t['v'] * (frame_no - t['last'])
            predicted = (t['box'][0] + shift[0], t['box'][1] + shift[1], t['box'][2] + shift[0], t['box'][3] + shift[1])
            size = max(t['box'][2] - t['box'][0], t['box'][3] - t['box'][1])
            distance = np.linalg.norm(center(predicted) - center(o['box'])) / (0.5 * size)
            score = min(distance, 1 - iou(predicted, o['box']) if iou(predicted, o['box']) > 0.2 else 1.0)
            if score < best_score:
                best, best_score = tid, score
        if best is None:
            # частина вже супроводжуваного об'єкта (розділена стовпом) - новий трек не створюється
            parts = [d for d in objects if 'id' in d and d['group'] == o['group'] and intersection_share(o['box'], d['box']) > 0.3]
            if parts:
                o['id'] = parts[0]['id']
                continue
            best = next_id
            tracks[best] = {'group': o['group'], 'hits': 0, 'votes': {}, 'moving': 0, 'zone': 0,
                            'v': np.zeros(2), 'box': o['box'], 'last': frame_no}
            next_id += 1
        t = tracks[best]
        if t['hits'] > 0:
            velocity = (center(o['box']) - center(t['box'])) / (frame_no - t['last'])
            t['v'] = 0.5 * t['v'] + 0.5 * velocity
        t['box'], t['last'] = o['box'], frame_no
        t['hits'] += 1
        t['votes'][o['class']] = t['votes'].get(o['class'], 0) + 1
        t['moving'] += o['state'] == 'рух'
        t['zone'] += o['box'][3] > ZONE
        o['id'] = best

    for tid in [tid for tid, t in tracks.items() if frame_no - t['last'] > max_lost * fps and t['hits'] < 5]:
        del tracks[tid]                     # короткі хибні треки видаляються

    return tracks, next_id

def track_summary (tracks, group):

    summary = {}
    for t in tracks.values():
        if t['group'] == group and t['hits'] >= 5 and t['zone'] >= 3:
            cls = max(t['votes'], key=t['votes'].get)
            state = 'рух' if t['moving'] > t['hits'] / 3 else 'стоїть'
            summary[(cls, state)] = summary.get((cls, state), 0) + 1

    return summary

'''
Візуалізація: рамка, номер треку, клас, ймовірність та стан
(cv.putText підтримує лише латиницю - підписи англійською)
'''

def draw_objects (frame, objects):

    for o in objects:
        (x1, y1, x2, y2), color = o['box'], COLORS[o['class']]
        thickness = 2 if o['state'] == 'рух' else 1
        cv.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = '%s %s %.0f%%' % (o.get('id', ''), LATIN[o['class']], o['p'] * 100)
        y = y1 - 6 if y1 - 6 > 12 else y1 + 14
        cv.putText(frame, label, (x1, y), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

    return frame

def draw_header (frame, text):

    cv.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv.putText(frame, text, (10, 21), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return frame

'''
Ідентифікація у відеопотоці: group = 'транспорт' (група вимог 1), 'людина' (група вимог 2)
або None - усі динамічні об'єкти з показом рівнів ієрархії
'''

def video_identification (filename, group, title, prefix):

    net = load_network()
    print('\n' + title)
    print('Навчання моделі фону MOG2...')
    subtractor = background_model(filename)

    cap = cv.VideoCapture(filename)
    fps = cap.get(cv.CAP_PROP_FPS)
    tracks, next_id, frame_no = {}, 1, 0
    timeline, snapshots, stages = [], {}, None
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        if frame_no % STEP:
            continue
        frame = frame_preparation(frame)

        # ------------------- ієрархія ідентифікації -------------------
        mask, regions = motion_detection(subtractor, frame)                 # рівень 1
        objects = ssd_identification(net, frame)                            # рівень 2
        raw = [o[:] for o in objects]
        objects, windows = roi_refinement(net, frame, regions, objects)     # рівень 3
        objects = hierarchical_classification(objects, mask)                # рівень 4
        if group:
            objects = [o for o in objects if o['group'] == group]
        tracks, next_id = tracking(tracks, objects, frame_no, next_id, fps) # супровід

        second = frame_no / fps
        moving = sum(o['state'] == 'рух' for o in objects)
        timeline.append((second, len(objects), moving, sum(o['group'] == 'транспорт' for o in objects),
                         sum(o['group'] == 'людина' for o in objects)))
        counted = sum(sum(track_summary(tracks, g).values()) for g in ([group] if group else ['транспорт', 'людина']))

        result = draw_objects(frame.copy(), objects)
        cv.line(result, (0, ZONE), (result.shape[1], ZONE), (0, 255, 255), 1)
        draw_header(result, '%s: %d in frame (%d moving) | unique: %d | %.1f s | ESC - stop'
                    % ('vehicles' if group == 'транспорт' else 'people' if group == 'людина' else 'objects',
                       len(objects), moving, counted, second))

        if group:
            cv.imshow(title, result)
        else:
            # вікно рівнів ієрархії: рух - маска - нейромережа (+ вікна уточнення) - результат
            level1 = frame.copy()
            for r in regions:
                cv.rectangle(level1, r[:2], r[2:], (0, 255, 255), 2)
            level2 = frame.copy()
            for name, p, b in raw:
                cv.rectangle(level2, b[:2], b[2:], (255, 255, 255), 2)
                cv.putText(level2, '%s %.0f%%' % (name, p * 100), (b[0], b[1] - 5), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
            for w in windows:
                cv.rectangle(level2, w[:2], w[2:], (0, 255, 255), 1)
            panels = [(level1, '1. motion regions (MOG2)'), (cv.cvtColor(mask, cv.COLOR_GRAY2BGR), '1. motion mask'),
                      (level2, '2-3. SSD + refinement windows'), (result, '4. hierarchy: class + state + track')]
            small = [draw_header(cv.resize(p, (WIDTH // 2, frame.shape[0] // 2)), t) for p, t in panels]
            stages = np.vstack([np.hstack(small[:2]), np.hstack(small[2:])])
            cv.imshow(title, stages)

        for s in SNAPSHOTS:
            if s not in snapshots and second >= s:
                snapshots[s] = (stages if not group else result).copy()
                cv.imwrite('results/%s_%02ds.jpg' % (prefix, s), snapshots[s])

        key = cv.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    elapsed = time.time() - start
    cap.release()
    cv.destroyAllWindows()

    print('Оброблено кадрів: %d за %.1f с (%.1f кадрів/с)' % (len(timeline), elapsed, len(timeline) / elapsed))
    for g in ([group] if group else ['транспорт', 'людина']):
        summary = track_summary(tracks, g)
        print('Група "%s": унікальних об\'єктів %d' % (g, sum(summary.values())))
        for (cls, state), n in sorted(summary.items()):
            print('   %-14s %-7s %3d' % (cls, state, n))
    t = np.array(timeline)
    print('У кадрі в середньому: %.1f об\'єктів, з них у русі %.1f; максимум %d'
          % (t[:, 1].mean(), t[:, 2].mean(), t[:, 1].max()))

    # підсумкове вікно: кадри відео та кількість об'єктів у часі
    plt.figure(figsize=(16, 9.5))
    plt.suptitle(title, fontsize=14)
    for i, s in enumerate(sorted(snapshots)):
        plt.subplot(2, 3, i + 1)
        plt.imshow(cv.cvtColor(snapshots[s], cv.COLOR_BGR2RGB)), plt.axis('off')
        plt.title('%d с' % s)
    plt.subplot(2, 1, 2)
    smooth = lambda y: np.convolve(y, np.ones(10) / 10, mode='same')      # ковзне середнє 0.5 с
    if group:
        lines = [(1, 'у кадрі', 'tab:blue'), (2, 'у русі', 'tab:red')]
    else:
        lines = [(3, 'транспорт', 'tab:red'), (4, 'люди', 'tab:green'), (2, 'у русі (усі)', 'tab:gray')]
    for col, label, color in lines:
        plt.plot(t[:, 0], t[:, col], color=color, alpha=0.25, linewidth=0.8)
        plt.plot(t[:, 0], smooth(t[:, col]), color=color, linewidth=2, label=label)
    plt.xlabel('час, с'), plt.ylabel('кількість об\'єктів (лінія - середнє за 0.5 с)')
    plt.grid(alpha=0.3), plt.legend()
    plt.tight_layout()
    show_figure(prefix + '_summary.jpg')

    return

'''
Інші ієрархічні класифікатори людей для порівняння:
каскад Хаара (повний зріст) та HOG + лінійний SVM
'''

def haar_people (frame):

    cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_fullbody.xml')
    gray = cv.equalizeHist(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
    rects = cascade.detectMultiScale(gray, 1.05, 3, minSize=(24, 48))

    return [(x, y, x + w, y + h) for (x, y, w, h) in rects]

def hog_people (frame):

    hog = cv.HOGDescriptor()
    hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)

    return [(x, y, x + w, y + h) for (x, y, w, h) in rects]

'''
Дослідження на кадрах відео: порівняння методів ідентифікації людей та автівок
і вплив порогу валідності нейромережі
'''

def research (filename, n=12):

    net = load_network()
    subtractor = background_model(filename)
    cap = cv.VideoCapture(filename)
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in np.linspace(total * 0.04, total * 0.96, n).astype(int):
        cap.set(cv.CAP_PROP_POS_FRAMES, k - 2 * STEP)
        for j in range(3):                  # кілька кадрів поспіль - модель руху актуальна
            ret, frame = cap.read()
            mask, regions = motion_detection(subtractor, frame_preparation(frame), learning=0.005)
        frames.append((k, frame_preparation(frame), mask, regions))
    cap.release()

    def ssd_group (frame, mask, regions, group, exmpl_blob=False, refine=False):
        objects = ssd_identification(net, frame, exmpl_blob=exmpl_blob)
        if refine:
            objects = roi_refinement(net, frame, regions, objects)[0]
        return [o['box'] for o in hierarchical_classification(objects, mask) if o['group'] == group]

    methods = {
        'людина': [('Хаар (повний зріст)', lambda f, m, r: haar_people(f)),
                   ('HOG + SVM', lambda f, m, r: hog_people(f)),
                   ('SSD, blob exmpl', lambda f, m, r: ssd_group(f, m, r, 'людина', exmpl_blob=True)),
                   ('SSD', lambda f, m, r: ssd_group(f, m, r, 'людина')),
                   ('SSD + уточнення', lambda f, m, r: ssd_group(f, m, r, 'людина', refine=True))],
        'транспорт': [('рух + геометрія', lambda f, m, r: [b for b in r if (b[2] - b[0]) > 1.3 * (b[3] - b[1]) and (b[2] - b[0]) * (b[3] - b[1]) > 2500]),
                      ('SSD, blob exmpl', lambda f, m, r: ssd_group(f, m, r, 'транспорт', exmpl_blob=True)),
                      ('SSD', lambda f, m, r: ssd_group(f, m, r, 'транспорт')),
                      ('SSD + уточнення', lambda f, m, r: ssd_group(f, m, r, 'транспорт', refine=True))]}

    truth = ground_truth('ground_truth.txt')
    stats = {}
    for group, ms in methods.items():
        print('\nІдентифікація: %s (%d кадрів, еталон - ручний підрахунок)' % (group, n))
        print('%-22s %10s %10s %10s %10s' % ('Метод', 'Середнє', 'Еталон', 'Похибка', 'мс/кадр'))
        stats[group] = []
        for name, method in ms:
            counts, start = [], time.time()
            for k, f, m, r in frames:
                counts.append(sum(b[3] > ZONE for b in method(f, m, r)))
            ms_frame = (time.time() - start) / n * 1000
            gt = np.array([truth[k][group] for k, f, m, r in frames])
            mae = np.abs(np.array(counts) - gt).mean()
            stats[group].append((name, np.mean(counts), mae, ms_frame))
            print('%-22s %10.2f %10.2f %10.2f %10.1f' % (name, np.mean(counts), gt.mean(), mae, ms_frame))

    # вікно: результат кожного методу на одному кадрі
    k, f, m, r = frames[2]
    plt.figure(figsize=(18, 9))
    plt.suptitle('Ідентифікація людей різними методами (кадр %.0f с)' % (k / 60), fontsize=14)
    for i, (name, method) in enumerate(methods['людина']):
        img = f.copy()
        for b in method(f, m, r):
            cv.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 0), 2)
        cv.line(img, (0, ZONE), (img.shape[1], ZONE), (0, 255, 255), 1)
        plt.subplot(2, 3, i + 1), plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB)), plt.axis('off')
        plt.title(name)
    img = f.copy()
    for b in methods['транспорт'][3][1](f, m, r):
        cv.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
    plt.subplot(2, 3, 6), plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB)), plt.axis('off')
    plt.title('автівки: SSD + уточнення')
    plt.tight_layout()
    show_figure('research_methods.jpg')

    # вікно: похибка підрахунку та час
    plt.figure(figsize=(16, 5.5))
    for j, (group, rows) in enumerate(stats.items()):
        plt.subplot(1, 3, j + 1)
        bars = plt.barh([row[0] for row in rows], [row[2] for row in rows], color='tab:green' if group == 'людина' else 'tab:red')
        plt.bar_label(bars, fmt='%.2f', fontsize=9)
        plt.gca().invert_yaxis(), plt.xlabel('середня похибка кількості на кадр')
        plt.title('Похибка підрахунку: ' + ('люди' if group == 'людина' else 'автівки'))
    plt.subplot(1, 3, 3)
    rows = stats['людина']
    bars = plt.barh([row[0] for row in rows], [row[3] for row in rows], color='tab:gray')
    plt.bar_label(bars, fmt='%.0f', fontsize=9)
    plt.gca().invert_yaxis(), plt.xlabel('мс на кадр'), plt.title('Час ідентифікації людей')
    plt.tight_layout()
    show_figure('research_errors.jpg')

    # вплив порогу валідності SSD
    thresholds = np.arange(0.2, 0.95, 0.05)
    curves = {'людина': [], 'транспорт': []}
    detections = [(hierarchical_classification(roi_refinement(net, f, r, ssd_identification(net, f, 0.2))[0], m))
                  for k, f, m, r in frames]
    for thr in thresholds:
        for group in curves:
            curves[group].append(np.mean([sum(o['group'] == group and o['p'] > thr and o['box'][3] > ZONE for o in d)
                                          for d in detections]))
    print('\nПоріг валідності SSD: середня кількість об\'єктів на кадр')
    print('%-8s %10s %10s' % ('поріг', 'люди', 'автівки'))
    for thr, a, b in zip(thresholds, curves['людина'], curves['транспорт']):
        print('%-8.2f %10.2f %10.2f' % (thr, a, b))
    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, curves['людина'], 'o-', color='tab:green', label='люди')
    plt.plot(thresholds, curves['транспорт'], 's-', color='tab:red', label='автівки')
    for group, color in (('людина', 'tab:green'), ('транспорт', 'tab:red')):
        gt = np.mean([truth[k][group] for k, f, m, r in frames])
        plt.axhline(gt, color=color, linestyle='--', alpha=0.6, label='еталон: ' + ('люди' if group == 'людина' else 'автівки'))
    plt.axvline(CONFIDENCE, color='k', linestyle=':', label='обраний поріг %.2f' % CONFIDENCE)
    plt.xlabel('поріг валідності'), plt.ylabel('об\'єктів на кадр'), plt.grid(alpha=0.3), plt.legend()
    plt.title('Вплив порогу валідності MobileNet-SSD')
    plt.tight_layout()
    show_figure('research_threshold.jpg')

    return

'''
Еталон для верифікації: ручний підрахунок людей та автівок на кадрах дослідження
'''

def ground_truth (filename):

    truth = {}
    for line in open(filename, encoding='utf8'):
        if line.strip() and not line.startswith('#'):
            k, people, vehicles = line.split()[:3]
            truth[int(k)] = {'людина': int(people), 'транспорт': int(vehicles)}

    return truth

# -------------------------- Головні виклики -----------------------------------

if __name__ == '__main__':

    os.makedirs('results', exist_ok=True)
    filename = 'intersection.mp4'
    print('Відео: ESC або q - зупинка; вікна з графіками: ENTER - наступне вікно; копії зберігаються в results')

    while True:
        print('\nОберіть режим:')
        print('1 - ідентифікація автівок (група вимог 1)')
        print('2 - ідентифікація людей (група вимог 2)')
        print('3 - усі динамічні об\'єкти з показом рівнів ієрархії')
        print('4 - дослідження: порівняння методів, поріг валідності')
        print('0 - вихід')
        mode = int(input('mode:'))

        if mode == 0:
            break
        if mode == 1:
            video_identification(filename, 'транспорт', 'Ідентифікація автівок у відеопотоці', 'cars')
        if mode == 2:
            video_identification(filename, 'людина', 'Ідентифікація людей у відеопотоці', 'people')
        if mode == 3:
            video_identification(filename, None, 'Ієрархія ідентифікації динамічних об\'єктів', 'hierarchy')
        if mode == 4:
            research(filename)
