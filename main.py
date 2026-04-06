import cv2, mediapipe as mp, numpy as np, time, threading, winsound

# Setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
cap = cv2.VideoCapture(0)

# Tracking my time
start_t = time.time()
bad_start = None
bad_total = 0

# Simple beep function
def beep():
    winsound.Beep(1000, 400)

# Main loop
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Make the video smaller so it runs faster
    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if res.pose_landmarks:
        # Get the 3 points I need: ear(7), shoulder(11), hip(23)
        pts = res.pose_landmarks.landmark
        p1 = np.array([pts[7].x, pts[7].y])
        p2 = np.array([pts[11].x, pts[11].y])
        p3 = np.array([pts[23].x, pts[23].y])

        # Math: calculate the angle of my posture
        rad = np.arctan2(p3[1]-p2[1], p3[0]-p2[0]) - np.arctan2(p1[1]-p2[1], p1[0]-p2[0])
        angle = np.abs(rad * 180.0 / np.pi)
        if angle > 180: angle = 360 - angle

        # Posture logic
        if angle < 160: # If the angle is too small, I'm slouching
            if bad_start is None: bad_start = time.time()
            elapsed = time.time() - bad_start
            bad_total += 1/30 # Rough way to track total bad time
            
            cv2.putText(frame, f"SLOUCHING: {int(elapsed)}s", (50,50), 1, 2, (0,0,255), 2)
            
            # If I slouch for more than 3 seconds, beep!
            if elapsed > 3:
                cv2.putText(frame, "SIT UP!", (50,100), 1, 3, (0,0,255), 3)
                # Beep every few seconds so it doesn't crash the video
                if int(elapsed) % 4 == 0:
                    threading.Thread(target=beep).start()
        else:
            bad_start = None # Reset if I sit up straight
            cv2.putText(frame, "GOOD POSTURE", (50,50), 1, 2, (0,255,0), 2)

        # Show results
        total_time = time.time() - start_t
        score = int(((total_time - bad_total) / total_time) * 100)
        cv2.putText(frame, f"Score: {score}%", (50,150), 1, 2, (255,255,0), 2)

        # Draw the skeleton lines
        mp.solutions.drawing_utils.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.imshow("My Posture AI", frame)
    if cv2.waitKey(1) & 0xFF == 27: break # Press Esc to quit

cap.release()
cv2.destroyAllWindows()

print(f"Final Score: {score}%")