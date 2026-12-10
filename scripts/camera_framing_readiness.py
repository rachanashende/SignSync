"""Conservative capture framing, not ASL correctness or an idle classifier."""
import numpy as np


def reason(packed):
    for side in ('left_hand','right_hand'):
        if not packed.get(side+'_present',False):return 'Show BOTH hands inside the frame before recording'
        xyz=np.asarray(packed.get(side+'_landmarks'))
        if xyz.shape!=(21,3) or not np.isfinite(xyz).all():return 'Invalid hand tracking; recording blocked'
        if np.any(xyz[:,:2]<.02) or np.any(xyz[:,:2]>.98):return 'Hands too near/outside image edge; move camera back or lower it'
    if not packed.get('pose_present',False):return 'Keep shoulders visible'
    pose=np.asarray(packed.get('pose_landmarks'))
    if pose.shape!=(33,3) or not np.isfinite(pose).all():return 'Invalid pose tracking'
    joints=pose[[11,12],:2]
    if np.any(joints<.02) or np.any(joints>.98):return 'Keep both shoulders inside the frame'
    return ''
