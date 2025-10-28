import pickle
import cv2
import mediapipe as mp
import numpy as np
import time


def load_model():
    try:
        with open('model.p', 'rb') as f:
            model_dict = pickle.load(f)
        model = model_dict['model']
        classes = model_dict['classes']
        print(f"Model loaded successfully. Classes: {classes}")
        return model, classes
    except FileNotFoundError:
        print("Model file 'model.p' not found! Please run rf_train.py first.")
        return None, None


def extract_hand_features(frame, hands):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    if not results.multi_hand_landmarks:
        return None, None, (None, None)

    handedness_list = getattr(results, 'multi_handedness', []) or []
    best_by_side = {
        'Left': {'area': -1.0, 'landmarks': None, 'xs': None, 'ys': None},
        'Right': {'area': -1.0, 'landmarks': None, 'xs': None, 'ys': None},
    }
    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        side = None
        if idx < len(handedness_list):
            side = handedness_list[idx].classification[0].label
        if side not in ('Left', 'Right'):
            side = 'Left' if best_by_side['Left']['landmarks'] is None else 'Right'
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_by_side[side]['area']:
            best_by_side[side] = {'area': area, 'landmarks': hand_landmarks, 'xs': xs, 'ys': ys}

    def hand_to_features(xs, ys, hand_landmarks):
        if hand_landmarks is None or xs is None or ys is None:
            return [0.0] * 42
        min_x, min_y = min(xs), min(ys)
        feats = []
        for i in range(len(hand_landmarks.landmark)):
            feats.append(xs[i] - min_x)
            feats.append(ys[i] - min_y)
        if len(feats) != 42:
            return [0.0] * 42
        return feats

    left_feats = hand_to_features(best_by_side['Left']['xs'], best_by_side['Left']['ys'], best_by_side['Left']['landmarks'])
    right_feats = hand_to_features(best_by_side['Right']['xs'], best_by_side['Right']['ys'], best_by_side['Right']['landmarks'])
    features = left_feats + right_feats

    to_draw = []
    if best_by_side['Left']['landmarks'] is not None:
        to_draw.append(best_by_side['Left']['landmarks'])
    if best_by_side['Right']['landmarks'] is not None:
        to_draw.append(best_by_side['Right']['landmarks'])

    all_xs = []
    all_ys = []
    if best_by_side['Left']['xs'] is not None:
        all_xs += best_by_side['Left']['xs']
    if best_by_side['Right']['xs'] is not None:
        all_xs += best_by_side['Right']['xs']
    if best_by_side['Left']['ys'] is not None:
        all_ys += best_by_side['Left']['ys']
    if best_by_side['Right']['ys'] is not None:
        all_ys += best_by_side['Right']['ys']

    if not all_xs or not all_ys:
        return None, None, (None, None)

    return features, to_draw, (all_xs, all_ys)


def main():
    model, classes = load_model()
    if model is None:
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not found at index 0, trying index 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Camera not found at index 1, trying index 2...")
            cap = cv2.VideoCapture(2)
            if not cap.isOpened():
                print("No camera found! Please check your camera connection.")
                return

    print("Camera opened successfully!")
    print("Press 'q' to quit, 's' to save current frame")

    prediction_history = []
    history_size = 5
    current_prediction = None
    confidence_threshold = 0.6

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame = cv2.flip(frame, 1)
        H, W, _ = frame.shape

        features, hand_landmarks, (x_, y_) = extract_hand_features(frame, hands)

        if features is not None and hand_landmarks is not None:
            for hand_landmark in hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmark,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )
            try:
                prediction_proba = model.predict_proba([np.asarray(features, dtype=np.float32)])
                prediction = model.predict([np.asarray(features, dtype=np.float32)])
                confidence = float(np.max(prediction_proba)) if hasattr(model, 'predict_proba') else 1.0
                if confidence > confidence_threshold:
                    predicted_class = prediction[0]
                    prediction_history.append(predicted_class)
                    if len(prediction_history) > history_size:
                        prediction_history.pop(0)
                    from collections import Counter
                    most_common = Counter(prediction_history).most_common(1)[0]
                    current_prediction = most_common[0]
                    if x_ and y_:
                        x1 = int(min(x_) * W) - 20
                        y1 = int(min(y_) * H) - 20
                        x2 = int(max(x_) * W) + 20
                        y2 = int(max(y_) * H) + 20
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"{current_prediction} ({confidence:.2f})"
                        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            except Exception as e:
                print(f"Prediction error: {e}")

        cv2.putText(frame, "Press 'q' to quit, 's' to save frame", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if current_prediction:
            cv2.putText(frame, f"Current: {current_prediction}", (10, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow('Turkish Sign Language Recognition', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"captured_frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Frame saved as {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



