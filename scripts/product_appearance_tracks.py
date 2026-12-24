"""Short image-supported product tracks; never fill fully occluded product boxes."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FlowPolicy:
    maximum_detector_gap_seconds: float = 1.25
    minimum_points: int = 5
    minimum_inlier_fraction: float = .6
    maximum_forward_backward_error: float = 1.5
    maximum_histogram_distance: float = .4
    maximum_scale_change: float = 1.2
    maximum_identity_gap_seconds: float = .4
    maximum_identity_center_distance: float = .75
    maximum_identity_histogram_distance: float = .45


def overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def appearance(image,box):
    a,b,c,d=np.round(box).astype(int)
    if a<0 or b<0 or c>image.shape[1] or d>image.shape[0] or min(c-a,d-b)<8:return None
    hsv=cv2.cvtColor(image[b:d,a:c],cv2.COLOR_BGR2HSV)
    histogram=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
    return cv2.normalize(histogram,None).flatten()


def points(gray,box):
    a,b,c,d=np.round(box).astype(int);mask=np.zeros_like(gray)
    margin=max(1,round(min(c-a,d-b)*.08));mask[max(0,b+margin):d-margin,max(0,a+margin):c-margin]=255
    return cv2.goodFeaturesToTrack(gray,maxCorners=60,qualityLevel=.01,minDistance=3,mask=mask,blockSize=3)


class AppearanceTracks:
    def __init__(self,fps,policy=None):
        if fps<=0:raise ValueError('Positive FPS required')
        self.fps=fps;self.policy=policy or FlowPolicy();self.previous=None;self.last_frame=None;self.tracks=[];self.next_id=1;self.identity_memory={}

    def propagate(self,track,image,gray,index):
        policy=self.policy
        if (index-track['detector_frame'])/self.fps>policy.maximum_detector_gap_seconds:return None
        old=track['points']
        if old is None or len(old)<policy.minimum_points:return None
        new,status,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,old,None,winSize=(21,21),maxLevel=3)
        if new is None:return None
        back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,new,None,winSize=(21,21),maxLevel=3)
        if back is None:return None
        error=np.linalg.norm(back-old,axis=2).reshape(-1)
        valid=(status.reshape(-1)>0)&(back_status.reshape(-1)>0)&(error<policy.maximum_forward_backward_error)
        if np.count_nonzero(valid)<policy.minimum_points:return None
        before=old.reshape(-1,2)[valid];after=new.reshape(-1,2)[valid]
        matrix,inliers=cv2.estimateAffinePartial2D(before,after,method=cv2.RANSAC,ransacReprojThreshold=2.)
        if matrix is None or inliers is None:return None
        fraction=float(inliers.mean());scale=float(np.hypot(matrix[0,0],matrix[1,0]))
        if fraction<policy.minimum_inlier_fraction or not 1/policy.maximum_scale_change<=scale<=policy.maximum_scale_change:return None
        corners=track['corners']
        transformed=cv2.transform(corners.reshape(1,-1,2),matrix).reshape(-1,2)
        box=[float(transformed[:,0].min()),float(transformed[:,1].min()),float(transformed[:,0].max()),float(transformed[:,1].max())]
        histogram=appearance(image,box)
        if histogram is None:return None
        distance=float(cv2.compareHist(track['appearance'],histogram,cv2.HISTCMP_BHATTACHARYYA))
        if distance>policy.maximum_histogram_distance:return None
        kept=after[inliers.reshape(-1)>0].reshape(-1,1,2).astype(np.float32)
        return dict(track,box=box,corners=transformed,points=kept,frame=index,observation_kind='optical_flow',
                    flow_evidence=dict(inlier_points=len(kept),inlier_fraction=round(fraction,4),
                                       median_forward_backward_error=round(float(np.median(error[valid])),4),
                                       histogram_distance=round(distance,4)))

    def step(self,index,image,detections):
        if self.last_frame is not None and index!=self.last_frame+1:raise ValueError('Optical flow requires consecutive frames')
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        propagated=[]
        if self.previous is not None:
            for track in self.tracks:
                prediction=self.propagate(track,image,gray,index)
                if prediction:propagated.append(prediction)
        # A fresh detector observation may retain an ID even when flow failed.
        # Prior boxes are association context only, never emitted as observations.
        propagated_ids={track['id'] for track in propagated}
        memory=[track for track in self.identity_memory.values() if (index-track['frame'])/self.fps<=self.policy.maximum_identity_gap_seconds]
        pool=propagated+[track for track in memory if track['id'] not in propagated_ids]
        used=set();updated=[]
        for detection in sorted(detections,key=lambda row:row['confidence'],reverse=True):
            histogram=appearance(image,detection['box'])
            if histogram is None:continue
            matches=sorted([(overlap(detection['box'],track['box']),j) for j,track in enumerate(pool) if track['id'] not in used],reverse=True)
            if matches and matches[0][0]>=.2:
                j=matches[0][1];identifier=pool[j]['id'];used.add(identifier)
            else:
                # Detector boxes can change shape abruptly as a packet rotates.
                # Re-identification uses fresh detector pixels, never a filled box.
                options=[]
                a,b,c,d=detection['box'];cx,cy=(a+c)/2,(b+d)/2;diagonal=np.hypot(c-a,d-b)
                for j,old in enumerate(pool):
                    if old['id'] in used:continue
                    x,y,z,t=old['box'];distance=np.hypot(cx-(x+z)/2,cy-(y+t)/2)/max(diagonal,np.hypot(z-x,t-y))
                    difference=float(cv2.compareHist(old['appearance'],histogram,cv2.HISTCMP_BHATTACHARYYA))
                    if distance<self.policy.maximum_identity_center_distance and difference<self.policy.maximum_identity_histogram_distance:
                        options.append((distance+difference,j))
                options.sort()
                if options and (len(options)==1 or options[1][0]-options[0][0]>.1):
                    identifier=pool[options[0][1]]['id'];used.add(identifier)
                else:identifier=self.next_id;self.next_id+=1
            a,b,c,d=detection['box']
            updated.append(dict(id=identifier,box=list(detection['box']),corners=np.float32([[a,b],[c,b],[c,d],[a,d]]),detector_confidence=float(detection['confidence']),
                                detector_frame=index,frame=index,appearance=histogram,points=points(gray,detection['box']),
                                observation_kind='detector',flow_evidence=None))
        updated.extend(track for track in propagated if track['id'] not in used and not any(overlap(track['box'],item['box'])>.3 for item in updated))
        self.identity_memory={track['id']:track for track in memory}
        self.identity_memory.update({track['id']:track for track in updated})
        self.previous=gray;self.last_frame=index;self.tracks=updated
        return [{key:value for key,value in track.items() if key not in ('points','appearance','corners')} for track in updated]
