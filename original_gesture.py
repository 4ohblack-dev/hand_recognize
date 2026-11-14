import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class OriginalGesture:
    def __init__(self) -> None:
        pass

    def pick(self, hand_landmarks)->int:
            if hand_landmarks is None or len(hand_landmarks) != 21:
                return False
    
            points = np.array([(point.x, point.y) for point in hand_landmarks])
            if not np.isfinite(points).all():
                return False
    
            # 手の大きさを基準にして、カメラとの距離による影響を抑える。
            palm_size = np.linalg.norm(points[9] - points[0])
            if palm_size < 1e-6:
                return False
            if np.linalg.norm(points[4] - points[8]) > palm_size * 0.2:
                return False
    
            # 各指の第2関節と第1関節が約135度以上なら伸びているとみなす。
            for base in (9, 13, 17):
                for joint in (base + 1, base + 2):
                    toward_base = points[joint - 1] - points[joint]
                    toward_tip = points[joint + 1] - points[joint]
                    length_product = np.linalg.norm(toward_base) * np.linalg.norm(toward_tip)
                    if length_product < 1e-12:
                        return False
                    cosine = np.dot(toward_base, toward_tip) / length_product
                    if cosine > -np.sqrt(0.5):
                        return False

            opening = np.linalg.norm(points[3] - points[7]) / palm_size

            if opening < 0.35:
                return 1  # Pick：丸をつぶした形
            return 2
            
    def threeFinger(self, hand_landmarks):
        if hand_landmarks is None or len(hand_landmarks) != 21:
            return False

        points = np.array([(point.x, point.y) for point in hand_landmarks])
        if not np.isfinite(points).all():
            return False

        # 手の大きさを基準にして、カメラとの距離による影響を抑える。
        palm_size = np.linalg.norm(points[9] - points[0])
        if palm_size < 1e-6:
            return False

        # 各指の第2関節と第1関節が約135度以上なら伸びているとみなす。
        for base in (5, 9, 13):
            for joint in (base + 1, base + 2):
                toward_base = points[joint - 1] - points[joint]
                toward_tip = points[joint + 1] - points[joint]
                length_product = np.linalg.norm(toward_base) * np.linalg.norm(toward_tip)
                if length_product < 1e-12:
                    return False
                cosine = np.dot(toward_base, toward_tip) / length_product
                if cosine > -np.sqrt(0.5):
                    return False

        pinky_base = points[17]
        pinky_pip = points[18]
        pinky_tip = points[20]
        if np.linalg.norm(pinky_tip - pinky_base) > np.linalg.norm(pinky_pip - pinky_base) * 1.5:
            return False
        if np.linalg.norm(points[4] - points[5]) > palm_size*0.6:
            return False        

        return True
    
    def fourFinger(self, hand_landmarks):
            if hand_landmarks is None or len(hand_landmarks) != 21:
                return False
    
            points = np.array([(point.x, point.y) for point in hand_landmarks])
            if not np.isfinite(points).all():
                return False
    
            # 手の大きさを基準にして、カメラとの距離による影響を抑える。
            palm_size = np.linalg.norm(points[9] - points[0])
            if palm_size < 1e-6:
                return False
    
            # 各指の第2関節と第1関節が約135度以上なら伸びているとみなす。
            for base in (5, 9, 13,17):
                for joint in (base + 1, base + 2):
                    toward_base = points[joint - 1] - points[joint]
                    toward_tip = points[joint + 1] - points[joint]
                    length_product = np.linalg.norm(toward_base) * np.linalg.norm(toward_tip)
                    if length_product < 1e-12:
                        return False
                    cosine = np.dot(toward_base, toward_tip) / length_product
                    if cosine > -np.sqrt(0.5):
                        return False
    
            if np.linalg.norm(points[4] - points[5]) > palm_size*0.3:
                return False 
    
            return True


    def ffkk(self,hand_landmarks):
        if hand_landmarks is None or len(hand_landmarks) != 21:
            return False

        points = np.array([(point.x, point.y) for point in hand_landmarks])
        if not np.isfinite(points).all():
            return False

        palm_size = np.linalg.norm(points[9] - points[0])
        if palm_size < 1e-6:
            return False

        base = 9
        for joint in (base + 1, base + 2):
            toward_base = points[joint - 1] - points[joint]
            toward_tip = points[joint + 1] - points[joint]
            length_product = np.linalg.norm(toward_base) * np.linalg.norm(toward_tip)
            if length_product < 1e-12:
                return False
            cosine = np.dot(toward_base, toward_tip) / length_product
            if cosine > -np.sqrt(0.5):
                return False

        for base in (5, 13, 17):
            joint = base + 1
            toward_base = points[base] - points[joint]
            toward_tip = points[base + 2] - points[joint]

            length_product = (
                np.linalg.norm(toward_base)
                * np.linalg.norm(toward_tip)
            )
            if length_product < 1e-12:
                return False

            cosine = np.dot(toward_base, toward_tip) / length_product
            if cosine <= -np.sqrt(0.5):
                return False
        if np.linalg.norm(points[4] - points[5]) > palm_size * 0.6:
            return False

        return True


        return True