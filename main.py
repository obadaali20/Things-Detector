qimport cv2

folder = './The Model'

thing_names = []

# read thing.names file
with open (f'{folder}/thing.names', 'rt') as f:
    thing_names = f.read().rstrip('\n').split('\n')

# detect the model & adjust input settings
net = cv2.dnn_DetectionModel(
    f'{folder}/frozen_inference_graph.pb',
    f'{folder}/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
)
net.setInputSize(320, 320)
net.setInputScale(1.0/127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

# displaying and exploring objects, and drawing on the screen
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Camera not found")
    exit()

while True :
    ret, frame = camera.read()

    if not ret :
        break
    frame_size = cv2.resize(frame, (1000, 650))
    class_ids, confs, boxes = net.detect(frame_size, confThreshold=0.5, nmsThreshold=0.4) 

    if len(class_ids) > 0:
        for class_id, conf, box in zip(class_ids.flatten(), confs.flatten(), boxes):
            label = f"{thing_names[class_id - 1]} {conf * 100:.0f}%"
            cv2.rectangle(frame_size, box, color=(0, 255, 0), thickness=3)
            cv2.putText(frame_size, label, (box[0] + 10, box[1] + 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else :
        print("Nothing has been revealed")
    if cv2.waitKey(1) & 0xff == ord('q'):
        break
    cv2.imshow("Thing Detector", frame_size)

camera.release()
cv2.destroyAllWindows()