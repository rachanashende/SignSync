"""Experimental word representation: geometry, placement, motion and missingness.

Separate from the frozen149 contract. No learned statistics, mirroring, rotation
alignment, temporal resampling or label changes. Motion never bridges a dropout.
"""
import numpy as np

VERSION='ASL_WORD_GEOM_MOTION_v1'
POSE_INDICES=[11,12,13,14,15,16,23,24]
EPS=1e-4
MAX_GAP_MS=250


def velocity(values,valid,timestamps):
    dt=np.diff(timestamps.astype(np.float64))/1000
    adjacent=valid[1:]&valid[:-1]
    gap=(dt>0)&(dt<=MAX_GAP_MS/1000)
    adjacent&=gap.reshape((-1,)+(1,)*(adjacent.ndim-1))
    mask=np.zeros_like(valid);mask[1:]=adjacent
    result=np.zeros_like(values,dtype=np.float32)
    differences=np.diff(values.astype(np.float64),axis=0)/dt.reshape((-1,)+(1,)*(values.ndim-1))
    result[1:][adjacent]=differences[adjacent].astype(np.float32)
    return result,mask


def convert(arrays,width,height):
    times=arrays['timestamps_ms'];count=len(times)
    if times.dtype!=np.int64 or times.shape!=(count,) or not 1<=count<=3000 or times[0]<0 or not np.all(np.diff(times)>0):
        raise ValueError('Invalid source timestamps/frame budget')
    if not 0<width<=16384 or not 0<height<=16384:raise ValueError('Verified image dimensions required')
    ok=arrays['inference_ok']
    if ok.shape!=(count,) or ok.dtype!=np.bool_:raise ValueError('Invalid inference mask')
    hands=[];detected=[]
    for group,size in [('left_hand',21),('right_hand',21),('pose',33)]:
        xyz=arrays[group+'_landmarks'];mask=arrays[group+'_present']
        if xyz.shape!=(count,size,3) or xyz.dtype!=np.float32 or not np.isfinite(xyz).all():raise ValueError('Invalid raw '+group)
        if mask.dtype!=np.bool_ or mask.shape!=(count,) or np.any(mask&~ok) or np.any(xyz[~mask]!=0):raise ValueError('Invalid source missingness')
        if group!='pose':hands.append(xyz);detected.append(mask)
    hand=np.stack(hands,axis=1).astype(np.float64)
    pose=arrays['pose_landmarks'].astype(np.float64)
    # Coordinates measured in units of image WIDTH: correct the Y aspect ratio.
    aspect=float(height)/width;hand[...,1]*=aspect;pose[...,1]*=aspect
    detected=np.stack(detected,axis=1)
    shoulders=pose[:,[11,12],:2];origin=shoulders.mean(axis=1)
    body_scale=np.linalg.norm(shoulders[:,0]-shoulders[:,1],axis=1)
    body_valid=ok&arrays['pose_present']&(body_scale>EPS)
    wrist=hand[:,:,0:1,:]
    local=hand-wrist
    palm_scale=np.sqrt(np.mean(np.sum(local[:,:,[5,9,13,17],:2]**2,axis=-1),axis=-1))
    geometry_valid=detected&(palm_scale>EPS)
    hand_body_valid=detected&body_valid[:,None]
    geometry=np.zeros((count,2,21,3),np.float32)
    geometry[geometry_valid]=(local[geometry_valid]/palm_scale[geometry_valid,None,None]).astype(np.float32)
    body_xy=np.zeros((count,2,21,2),np.float32)
    candidate=(hand[...,:2]-origin[:,None,None,:])/np.where(body_valid,body_scale,1)[:,None,None,None]
    body_xy[hand_body_valid]=candidate[hand_body_valid].astype(np.float32)
    pose_xy=np.zeros((count,len(POSE_INDICES),2),np.float32)
    pose_xy[body_valid]=((pose[body_valid][:,POSE_INDICES,:2]-origin[body_valid,None,:])/body_scale[body_valid,None,None]).astype(np.float32)
    scale_ratio=np.zeros((count,2),np.float32)
    scale_valid=geometry_valid&hand_body_valid
    ratios=palm_scale/np.where(body_valid,body_scale,1)[:,None]
    scale_ratio[scale_valid]=ratios[scale_valid].astype(np.float32)
    geom_velocity,geom_velocity_valid=velocity(geometry,geometry_valid,times)
    body_velocity,body_velocity_valid=velocity(body_xy,hand_body_valid,times)
    pose_velocity,pose_velocity_valid=velocity(pose_xy,body_valid,times)
    output=dict(hand_geometry_xyz=geometry,hand_body_xy=body_xy,pose_body_xy=pose_xy,hand_to_body_scale=scale_ratio,
        hand_geometry_velocity=geom_velocity,hand_body_velocity=body_velocity,pose_body_velocity=pose_velocity,
        hand_detected=detected,pose_detected=arrays['pose_present'].copy(),inference_ok=ok.copy(),
        hand_geometry_valid=geometry_valid,hand_body_valid=hand_body_valid,body_reference_valid=body_valid,
        hand_scale_valid=scale_valid,hand_geometry_velocity_valid=geom_velocity_valid,
        hand_body_velocity_valid=body_velocity_valid,pose_body_velocity_valid=pose_velocity_valid,
        timestamps_ms=times.copy(),frame_indices=arrays['frame_indices'].copy(),
        width=np.asarray(width,np.int32),height=np.asarray(height,np.int32),schema_version=np.asarray(VERSION))
    # Named blocks are the contract; flat coordinates are a convenience, not the frozen model input.
    blocks=['hand_geometry_xyz','hand_body_xy','pose_body_xy','hand_to_body_scale',
            'hand_geometry_velocity','hand_body_velocity','pose_body_velocity']
    output['features']=np.concatenate([output[k].reshape(count,-1) for k in blocks],axis=1)
    if output['features'].shape!=(count,454) or not np.isfinite(output['features']).all():raise ValueError('Invalid derived features')
    return output


def schema():
    return dict(version=VERSION,status='EXPERIMENTAL_NOT_TRAINED_NOT_FROZEN_MODEL_COMPATIBLE',
        hand_order=['MediaPipe left','MediaPipe right'],pose_indices=POSE_INDICES,
        dimensions=dict(hand_geometry_xyz=[2,21,3],hand_body_xy=[2,21,2],pose_body_xy=[8,2],hand_to_body_scale=[2],
            hand_geometry_velocity=[2,21,3],hand_body_velocity=[2,21,2],pose_body_velocity=[8,2]),
        flat_offsets=dict(hand_geometry_xyz=[0,126],hand_body_xy=[126,210],pose_body_xy=[210,226],hand_to_body_scale=[226,228],
            hand_geometry_velocity=[228,354],hand_body_velocity=[354,438],pose_body_velocity=[438,454]),
        units='X,Y in image-width units before relative scaling; per-hand wrist-relative Z, not shared metric depth; velocities per second',
        aspect='Y *= source_height/source_width; no camera calibration or world-metric claim',
        hand_reference='wrist0; RMS XY wrist-to-MCP5/9/13/17 scale; preserve orientation',
        body_reference='midpoint of pose11/12 shoulders; XY Euclidean shoulder span',
        missingness='zeros plus separate source-detection, geometric-reference and velocity-valid masks; no identity fallback',
        motion_gap_ms=MAX_GAP_MS,temporal='all source frames and original timestamps; no60-frame resampling',
        limitations='No per-point confidence in old archives; group-present does not guarantee visible joints. Pose/hand Z have different origins; no cross-group depth subtraction.')
