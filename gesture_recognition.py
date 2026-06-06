import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        success, img = cap.read()
        if not success:
            break

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        gesture = "No Hand"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    img,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                tips = [4, 8, 12, 16, 20]

                fingers = []

                fingers.append(
                    hand_landmarks.landmark[4].x >
                    hand_landmarks.landmark[3].x
                )

                for tip in tips[1:]:
                    fingers.append(
                        hand_landmarks.landmark[tip].y <
                        hand_landmarks.landmark[tip - 2].y
                    )

                if sum(fingers) == 0:
                    gesture = "Fist"

                elif sum(fingers) == 5:
                    gesture = "Open Palm"

                elif fingers[0] and sum(fingers[1:]) == 0:
                    gesture = "Thumbs Up"

                cv2.putText(
                    img,
                    gesture,
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Hand Gesture Recognition", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()