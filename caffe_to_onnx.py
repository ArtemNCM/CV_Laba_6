'''
Конвертація навченої нейромережі MobileNet-SSD (Caffe) у формат ONNX.

У OpenCV 5 імпортер Caffe видалено (cv.dnn.readNetFromCaffe відсутній):
"Caffe importer has been removed. Please use ONNX-converted models or use an older OpenCV version."
Тому ваги MobileNetSSD_deploy.caffemodel переносяться в ONNX без зміни:
1. Структура мережі - текстовий опис MobileNetSSD_deploy.prototxt.txt;
2. Ваги - двійковий файл .caffemodel (формат protobuf), розбирається напряму;
3. Шари Convolution, ReLU, Permute, Flatten, Concat, Reshape, Softmax -> вузли ONNX;
4. Шар PriorBox (якірні рамки SSD) не залежить від зображення -> константа mbox_priorbox;
5. Шар DetectionOutput (декодування рамок + NMS) реалізовано в lab6.py.

Скрипт запускається один раз, результат - models/MobileNetSSD_deploy.onnx.

Package                  Version
------------------------ -----------
numpy                    2.5.4
onnx                     1.23.2

'''

import re
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

'''
Розбір текстового опису мережі prototxt у вкладені словники:
повторювані поля (layer, bottom, variance, ...) збираються у списки
'''

def read_prototxt (filename):

    text = open(filename, encoding='utf8').read()
    tokens = re.findall(r'"[^"]*"|[{}:]|[^\s{}:"]+', text)

    def parse (i):
        node = {}
        while i < len(tokens) and tokens[i] != '}':
            key = tokens[i]
            if tokens[i + 1] == ':':
                value = tokens[i + 2].strip('"')
                try:
                    value = float(value)
                except ValueError:
                    pass
                i += 3
            else:                                   # key { ... }
                value, i = parse(i + 2)
                i += 1
            node.setdefault(key, []).append(value)
        return node, i

    return parse(0)[0]

'''
Розбір двійкового файлу .caffemodel (формат Google protobuf):
кожне поле = ключ (номер поля, тип) + значення; NetParameter.layer = поле 100,
LayerParameter: name = 1, blobs = 7; BlobProto: data = 5, shape = 7
'''

def read_varint (data, i):

    result, shift = 0, 0
    while True:
        b = data[i]
        result |= (b & 0x7F) << shift
        i += 1
        shift += 7
        if b < 0x80:
            return result, i

def read_message (data):

    fields, i = [], 0
    while i < len(data):
        key, i = read_varint(data, i)
        number, wire = key >> 3, key & 7
        if wire == 0:                               # varint
            value, i = read_varint(data, i)
        elif wire == 1:                             # 64 біти
            value, i = data[i:i + 8], i + 8
        elif wire == 2:                             # довжина + байти
            size, i = read_varint(data, i)
            value, i = data[i:i + size], i + size
        elif wire == 5:                             # 32 біти
            value, i = data[i:i + 4], i + 4
        else:
            raise ValueError('невідомий тип поля protobuf: %d' % wire)
        fields.append((number, wire, value))
    return fields

def read_caffemodel (filename):

    data = open(filename, 'rb').read()
    weights = {}
    for number, wire, layer in read_message(data):
        if number != 100:                           # NetParameter.layer
            continue
        name, blobs = None, []
        for n, w, value in read_message(layer):
            if n == 1:
                name = value.decode()
            if n == 7:                              # BlobProto
                shape, values = [], []
                for bn, bw, bv in read_message(value):
                    if bn == 7:                     # BlobShape.dim
                        for dn, dw, dv in read_message(bv):
                            if dw == 2:
                                j = 0
                                while j < len(dv):
                                    d, j = read_varint(dv, j)
                                    shape.append(d)
                            else:
                                shape.append(dv)
                    if bn == 5:                     # data (float32)
                        values.append(np.frombuffer(bv, dtype='<f4'))
                blobs.append(np.concatenate(values).reshape(shape))
        if blobs:
            weights[name] = blobs
    return weights

'''
PriorBox SSD: для кожної комірки карти ознак розміром fh x fw - набір якірних рамок
центр  cx = (j + offset) / fw,  cy = (i + offset) / fh
розміри: min_size; sqrt(min_size * max_size); min_size * sqrt(ar) x min_size / sqrt(ar) для ar, 1/ar
результат - як у Caffe: [1, 2, N*4] - координати рамок та дисперсії (variance)
'''

def prior_boxes (param, fh, fw, size=300):

    min_size = param['min_size'][0]
    max_size = param['max_size'][0] if 'max_size' in param else None
    ratios = []
    for ar in param.get('aspect_ratio', []):
        ratios.append(ar)
        if param.get('flip', ['true'])[0] == 'true':
            ratios.append(1.0 / ar)
    offset = param.get('offset', [0.5])[0]

    sizes = [(min_size, min_size)]
    if max_size:
        sizes.append((np.sqrt(min_size * max_size),) * 2)
    for ar in ratios:
        sizes.append((min_size * np.sqrt(ar), min_size / np.sqrt(ar)))

    boxes = []
    for i in range(fh):
        for j in range(fw):
            cx, cy = (j + offset) / fw, (i + offset) / fh
            for w, h in sizes:
                boxes.append([cx - w / size / 2, cy - h / size / 2, cx + w / size / 2, cy + h / size / 2])
    boxes = np.array(boxes, dtype=np.float32).ravel()
    variance = np.tile(np.array(param['variance'], dtype=np.float32), len(boxes) // 4)

    return np.stack([boxes, variance])[None]

'''
Побудова графа ONNX за шарами prototxt з вагами caffemodel
'''

def caffe_to_onnx (prototxt, caffemodel, onnxfile):

    net = read_prototxt(prototxt)
    weights = read_caffemodel(caffemodel)
    size = int(net['input_shape'][0]['dim'][2])

    nodes, inits, shapes, priors = [], [], {}, {}
    tensor = {'data': 'data'}                       # ім'я blob Caffe -> поточний тензор ONNX
    shapes['data'] = (size, size)

    for layer in net['layer']:
        name, kind = layer['name'][0], layer['type'][0]
        bottom = [tensor.get(b, b) for b in layer.get('bottom', [])]
        top = layer['top'][0]

        if kind == 'Convolution':
            p = layer['convolution_param'][0]
            k, s = int(p['kernel_size'][0]), int(p.get('stride', [1])[0])
            pad, group = int(p.get('pad', [0])[0]), int(p.get('group', [1])[0])
            inits.append(numpy_helper.from_array(weights[name][0], name + '_W'))
            inputs = [bottom[0], name + '_W']
            if len(weights[name]) > 1:
                inits.append(numpy_helper.from_array(weights[name][1], name + '_b'))
                inputs.append(name + '_b')
            nodes.append(helper.make_node('Conv', inputs, [name], kernel_shape=[k, k], strides=[s, s],
                                          pads=[pad] * 4, group=group))
            h, w = shapes[bottom[0]]
            shapes[name] = ((h + 2 * pad - k) // s + 1, (w + 2 * pad - k) // s + 1)
        elif kind == 'ReLU':
            nodes.append(helper.make_node('Relu', bottom, [name]))
            shapes[name] = shapes[bottom[0]]
        elif kind == 'Permute':
            order = [int(v) for v in layer['permute_param'][0]['order']]
            nodes.append(helper.make_node('Transpose', bottom, [name], perm=order))
        elif kind == 'Flatten':
            nodes.append(helper.make_node('Flatten', bottom, [name], axis=1))
        elif kind == 'Reshape':
            dims = np.array(layer['reshape_param'][0]['shape'][0]['dim'], dtype=np.int64)
            inits.append(numpy_helper.from_array(dims, name + '_shape'))
            nodes.append(helper.make_node('Reshape', [bottom[0], name + '_shape'], [name]))
        elif kind == 'Softmax':
            axis = int(layer['softmax_param'][0]['axis'][0])
            nodes.append(helper.make_node('Softmax', bottom, [name], axis=axis))
        elif kind == 'PriorBox':
            fh, fw = shapes[bottom[0]]
            priors[name] = prior_boxes(layer['prior_box_param'][0], fh, fw, size)
            print('%-24s карта ознак %2d x %-2d -> %5d рамок' % (name, fh, fw, priors[name].shape[2] // 4))
        elif kind == 'Concat':
            axis = int(layer['concat_param'][0]['axis'][0])
            if all(b in priors for b in bottom):    # якірні рамки - константа
                inits.append(numpy_helper.from_array(np.concatenate([priors[b] for b in bottom], axis=2), name + '_const'))
                nodes.append(helper.make_node('Identity', [name + '_const'], [name]))
            else:
                nodes.append(helper.make_node('Concat', bottom, [name], axis=axis))
        elif kind == 'DetectionOutput':
            continue                                # реалізовано в lab6.py
        else:
            raise ValueError('шар не підтримується: ' + kind)
        tensor[top] = name

    n = sum(p.shape[2] for p in priors.values()) // 4   # кількість якірних рамок
    outputs = {'mbox_loc': [1, n * 4], 'mbox_conf_flatten': [1, n * 21], 'mbox_priorbox': [1, 2, n * 4]}
    graph = helper.make_graph(nodes, 'MobileNet-SSD',
                              [helper.make_tensor_value_info('data', TensorProto.FLOAT, [1, 3, size, size])],
                              [helper.make_tensor_value_info(o, TensorProto.FLOAT, d) for o, d in outputs.items()],
                              inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, onnxfile)
    print('Шарів Caffe з вагами: %d, вузлів ONNX: %d -> %s' % (len(weights), len(nodes), onnxfile))

    return

# -------------------------- Головні виклики -----------------------------------

if __name__ == '__main__':

    caffe_to_onnx('models/MobileNetSSD_deploy.prototxt.txt', 'models/MobileNetSSD_deploy.caffemodel',
                  'models/MobileNetSSD_deploy.onnx')
