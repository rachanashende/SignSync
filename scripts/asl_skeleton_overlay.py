"""Preview-only topology and drawing. Never changes landmarks or model features."""

import math
import cv2

# Matches installed MediaPipe Tasks HandLandmarksConnections.HAND_CONNECTIONS.
HAND_CONNECTIONS = ((0,1),(0,5),(5,9),(9,13),(13,17),(0,17),
    (1,2),(2,3),(3,4),(5,6),(6,7),(7,8),(9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),(17,18),(18,19),(19,20))
POSE_CONNECTIONS = ((11,13),(13,15),(12,14),(14,16),(11,12))
LEFT = (0,230,0)
RIGHT = (0,120,255)
SHOULDERS = (255,220,0)
MIN_DRAW_SCORE = .5  # Display-only visibility/presence gate, never an ML threshold.
MAX_WRIST_BRIDGE_DIAGONAL = .10


def pixel(point,width,height):
    x,y = float(point[0]),float(point[1])
    if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x < 1 and 0 <= y < 1):return None
    return int(x*width),int(y*height)


def pose_reliable(index,landmarks):
    if landmarks is None:return True  # Packed fixtures may have group masks only.
    if index >= len(landmarks):return False
    for name in ('visibility','presence'):
        value = getattr(landmarks[index],name,None)
        if value is not None and (not math.isfinite(value) or value < MIN_DRAW_SCORE):return False
    return True


def draw_skeleton(image,packed,pose_landmarks=None):
    """Draw on the caller's preview copy, using original image-normalized XYZ.

    Missing scores remain unknown; group presence, finite coordinates and bounds
    still apply. Bridges join same-anatomical-side wrists only when spatially near.
    No clipping, interpolation, joint substitution or left/right swapping occurs.
    """
    height,width = image.shape[:2]
    pose = {}
    if packed['pose_present'] and len(packed['pose_landmarks']) == 33:
        pose = {i:pixel(packed['pose_landmarks'][i],width,height) if pose_reliable(i,pose_landmarks) else None for i in range(11,17)}
        for a,b in POSE_CONNECTIONS:
            if pose[a] is not None and pose[b] is not None:
                color = SHOULDERS if (a,b) == (11,12) else LEFT if a in (11,13) else RIGHT
                cv2.line(image,pose[a],pose[b],color,2,cv2.LINE_AA)
        for i,point in pose.items():
            if point is not None:cv2.circle(image,point,4,LEFT if i%2 else RIGHT,-1,cv2.LINE_AA)
    for name,color,wrist in (('left_hand',LEFT,15),('right_hand',RIGHT,16)):
        if not packed[name+'_present'] or len(packed[name+'_landmarks']) != 21:continue
        points = [pixel(point,width,height) for point in packed[name+'_landmarks']]
        for a,b in HAND_CONNECTIONS:
            if points[a] is not None and points[b] is not None:cv2.line(image,points[a],points[b],color,2,cv2.LINE_AA)
        for point in points:
            if point is not None:cv2.circle(image,point,3,color,-1,cv2.LINE_AA)
        arm_wrist = pose.get(wrist)
        if arm_wrist is not None and points[0] is not None:
            distance = math.hypot(arm_wrist[0]-points[0][0],arm_wrist[1]-points[0][1])
            if distance <= MAX_WRIST_BRIDGE_DIAGONAL*math.hypot(width,height):
                cv2.line(image,arm_wrist,points[0],color,1,cv2.LINE_AA)
