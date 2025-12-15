import cv2
import numpy as np
from typing import Optional

class ROIVisualizer:
    """ROI 区域可视化工具"""
    
    @staticmethod
    def draw_roi_box(frame: np.ndarray, roi_config) -> np.ndarray:
        """
        在画面上绘制 ROI 边界框
        Args:
            frame: BGR 图像
            roi_config: ROI 配置对象
        Returns:
            标注后的图像
        """
        if not roi_config.enabled:
            return frame
        
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # 计算像素坐标
        x_start = int(w * roi_config.x_start)
        y_start = int(h * roi_config.y_start)
        x_end = int(w * roi_config.x_end)
        y_end = int(h * roi_config.y_end)
        
        # 绘制 ROI 边界框（绿色）
        cv2.rectangle(annotated, (x_start, y_start), (x_end, y_end), (0, 255, 0), 3)
        
        # 绘制外部被忽略区域（半透明红色）
        overlay = annotated.copy()
        
        # 顶部
        if y_start > 0:
            cv2.rectangle(overlay, (0, 0), (w, y_start), (0, 0, 255), -1)
        
        # 底部
        if y_end < h:
            cv2.rectangle(overlay, (0, y_end), (w, h), (0, 0, 255), -1)
        
        # 左侧
        if x_start > 0:
            cv2.rectangle(overlay, (0, y_start), (x_start, y_end), (0, 0, 255), -1)
        
        # 右侧
        if x_end < w:
            cv2.rectangle(overlay, (x_end, y_start), (w, y_end), (0, 0, 255), -1)
        
        # 混合透明效果
        annotated = cv2.addWeighted(annotated, 0.7, overlay, 0.3, 0)
        
        # 绘制坐标信息
        text_info = [
            f"ROI Region",
            f"X: {roi_config.x_start:.0%} - {roi_config.x_end:.0%}",
            f"Y: {roi_config.y_start:.0%} - {roi_config.y_end:.0%}",
            f"Size: {x_end-x_start}x{y_end-y_start}px"
        ]
        
        y_offset = 30
        for text in text_info:
            cv2.putText(annotated, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 2)
            y_offset += 30
        
        # 绘制像素坐标
        cv2.putText(annotated, f"({x_start}, {y_start})", (x_start+5, y_start-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(annotated, f"({x_end}, {y_end})", (x_end-80, y_end+20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return annotated
    
    @staticmethod
    def create_comparison(original: np.ndarray, roi_config, image_processor) -> np.ndarray:
        """
        创建原始画面和 ROI 裁剪后的对比图
        Args:
            original: 原始 BGR 图像
            roi_config: ROI 配置
            image_processor: 图像处理器
        Returns:
            对比图（左边原始，右边 ROI）
        """
        # 在原始画面上绘制 ROI 边界
        with_roi_box = ROIVisualizer.draw_roi_box(original, roi_config)
        
        # 裁剪 ROI 区域
        h, w = original.shape[:2]
        x_start = int(w * roi_config.x_start)
        y_start = int(h * roi_config.y_start)
        x_end = int(w * roi_config.x_end)
        y_end = int(h * roi_config.y_end)
        
        roi_cropped = original[y_start:y_end, x_start:x_end]
        
        # 调整大小使两边高度一致
        max_h = max(with_roi_box.shape[0], roi_cropped.shape[0])
        
        left_resized = with_roi_box.copy()
        right_resized = cv2.resize(roi_cropped, 
                                   (int(roi_cropped.shape[1] * max_h / roi_cropped.shape[0]), max_h))
        
        # 水平拼接
        comparison = np.hstack([left_resized, right_resized])
        
        # 添加标题
        cv2.putText(comparison, "Original with ROI Box", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        right_x = left_resized.shape[1]
        cv2.putText(comparison, "ROI Cropped Area", (right_x + 10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return comparison
