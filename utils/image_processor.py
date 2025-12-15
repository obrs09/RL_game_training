import cv2
import numpy as np

class ImageProcessor:
    """游戏画面处理"""
    
    @staticmethod
    def preprocess(frame: np.ndarray, target_shape: tuple, roi_config, scale_factor: float = 1.0) -> np.ndarray:
        """
        预处理图像：ROI 裁剪 -> 缩放 -> 灰度化
        
        Args:
            frame: 原始游戏画面 (如 1307x1160)
            target_shape: 目标形状 (height, width)，应为 ROI 裁剪后再缩放的最终大小
            roi_config: ROI 配置对象
            scale_factor: 缩放因子（应用于 ROI 裁剪后的画面）
            
        Returns:
            处理后的图像
        """
        # ROI 裁剪
        if roi_config.enabled:
            h, w = frame.shape[:2]
            x_start = int(w * roi_config.x_start)
            x_end = int(w * roi_config.x_end)
            y_start = int(h * roi_config.y_start)
            y_end = int(h * roi_config.y_end)
            frame = frame[y_start:y_end, x_start:x_end]
        
        # 应用缩放因子
        if scale_factor != 1.0:
            scaled_height = int(frame.shape[0] * scale_factor)
            scaled_width = int(frame.shape[1] * scale_factor)
            frame = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        
        # 灰度化
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        return frame
    
    @staticmethod
    def normalize(frame: np.ndarray) -> np.ndarray:
        """归一化到 [0, 1]"""
        return frame.astype(np.float32) / 255.0
