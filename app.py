from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
import cv2
import pandas as pd
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from ultralytics import YOLO
from werkzeug.utils import secure_filename
import torch

# 初始化Flask应用
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB文件大小限制

# 路径配置
DATASET_PATH = r"F:\bee\Bee_Detection-main"
UPLOAD_FOLDER = os.path.join("data", "uploads")
RESULTS_FOLDER = os.path.join("data", "results")
MODEL_PATH = os.path.join("models", "yolov8n_bee.pt")
TRAINED_MODEL_PATH = os.path.join("models", "yolov8n_bee_trained.pt")

# 创建必要的文件夹
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs("models", exist_ok=True)

# 【新增】检测参数优化配置（核心提升精度）
DETECTION_CONFIG = {
    "conf_threshold": 0.15,  # 置信度阈值（过滤低置信度误检）
    "iou_threshold": 0.4,  # NMS交并比阈值（去除重复框）
    "img_size": 1024,  # 输入尺寸（平衡精度和速度）
    "bee_class_id": 0,  # 蜜蜂类别ID（确保与训练一致）
    "min_bbox_area": 300,  # 最小检测框面积（过滤过小噪声框）
    "max_bbox_area": 50000  # 最大检测框面积（过滤过大误检框）
}


# 静态文件路由
@app.route('/data/results/<path:filename>')
def serve_result_file(filename):
    return send_from_directory(RESULTS_FOLDER, filename)


@app.route('/data/uploads/<path:filename>')
def serve_upload_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# 模型加载函数
def load_model():
    try:
        if os.path.exists(TRAINED_MODEL_PATH):
            model = YOLO(TRAINED_MODEL_PATH)
            print("加载训练好的蜜蜂检测模型")
        elif os.path.exists(MODEL_PATH):
            model = YOLO(MODEL_PATH)
            print("加载预训练蜜蜂检测模型")
        else:
            model = YOLO('yolov8n.pt')
            print("使用基础YOLOv8模型")

        print("模型加载成功")
        return model
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        return None


# 全局模型变量
model = load_model()


# 清理文件夹函数
def cleanup_folder(folder_path):
    if not os.path.exists(folder_path):
        return
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
                print(f"已删除旧文件: {filename}")
        except Exception as e:
            print(f"删除文件 {filename} 时出错: {str(e)}")


# 路由
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/project_overview")
def project_overview():
    return render_template("project_overview.html")


@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    })


# 【新增】非极大值抑制（NMS）后处理（去除重复检测框）
def apply_nms(detections, iou_threshold):
    """
    对检测框应用NMS，保留最优检测框
    detections格式: [x1, y1, x2, y2, conf, cls_id]
    """
    if len(detections) == 0:
        return []

    # 按置信度排序
    sorted_detections = sorted(detections, key=lambda x: x[4], reverse=True)
    keep = []

    while sorted_detections:
        # 保留置信度最高的框
        current = sorted_detections.pop(0)
        keep.append(current)

        # 计算与剩余框的IoU，移除高重叠框
        filtered = []
        for det in sorted_detections:
            # 计算IoU
            x1, y1, x2, y2 = current[:4]
            x1_, y1_, x2_, y2_ = det[:4]

            area = (x2 - x1) * (y2 - y1)
            area_ = (x2_ - x1_) * (y2_ - y1_)

            inter_x1 = max(x1, x1_)
            inter_y1 = max(y1, y1_)
            inter_x2 = min(x2, x2_)
            inter_y2 = min(y2, y2_)
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

            iou = inter_area / (area + area_ - inter_area) if (area + area_ - inter_area) > 0 else 0

            if iou < iou_threshold:
                filtered.append(det)

        sorted_detections = filtered

    return keep


# 图像处理函数（高精度优化版）
def process_image(image_path, filename, start_time):
    print(f"\n开始处理图像: {image_path}")

    # 使用优化后的检测参数
    results = model.predict(
        source=image_path,
        conf=DETECTION_CONFIG["conf_threshold"],  # 提高置信度阈值
        iou=DETECTION_CONFIG["iou_threshold"],
        imgsz=DETECTION_CONFIG["img_size"],
        verbose=False,
        cls=[DETECTION_CONFIG["bee_class_id"]]
    )

    # 调试信息
    print("=== 图像检测调试信息 ===")
    print(f"Results类型: {type(results)} | 长度: {len(results)}")
    bee_count = 0
    dets = []  # 存储原始检测框

    # 处理检测结果
    if isinstance(results, list) and len(results) > 0 and isinstance(results[0], torch.Tensor):
        print(f"检测结果为张量格式，形状: {results[0].shape}")
        dets = results[0].cpu().numpy()  # 转换为numpy数组

        # 【新增】检测框过滤（提升精度核心步骤）
        filtered_dets = []
        for det in dets:
            if len(det) >= 6:
                x1, y1, x2, y2, conf, cls_id = det
                cls_id = int(cls_id)
                bbox_area = (x2 - x1) * (y2 - y1)  # 计算检测框面积

                # 过滤条件：类别正确 + 置信度达标 + 面积合理
                if (cls_id == DETECTION_CONFIG["bee_class_id"] and
                        conf >= DETECTION_CONFIG["conf_threshold"] and
                        DETECTION_CONFIG["min_bbox_area"] <= bbox_area <= DETECTION_CONFIG["max_bbox_area"]):

                    filtered_dets.append(det)
                    print(
                        f"  保留框: 类别ID={cls_id} | 置信度={conf:.4f} | 面积={bbox_area:.1f} | 坐标=[{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]")
                else:
                    # 输出过滤原因，便于调试
                    reason = []
                    if cls_id != DETECTION_CONFIG["bee_class_id"]:
                        reason.append(f"类别不符（{cls_id}≠{DETECTION_CONFIG['bee_class_id']}）")
                    if conf < DETECTION_CONFIG["conf_threshold"]:
                        reason.append(f"置信度过低（{conf:.4f}<{DETECTION_CONFIG['conf_threshold']}）")
                    if bbox_area < DETECTION_CONFIG["min_bbox_area"]:
                        reason.append(f"面积过小（{bbox_area:.1f}<{DETECTION_CONFIG['min_bbox_area']}）")
                    if bbox_area > DETECTION_CONFIG["max_bbox_area"]:
                        reason.append(f"面积过大（{bbox_area:.1f}>{DETECTION_CONFIG['max_bbox_area']}）")
                    print(f"  过滤框: 置信度={conf:.4f} | 原因={', '.join(reason)}")

        # 【新增】应用NMS去除重复框
        nms_dets = apply_nms(filtered_dets, DETECTION_CONFIG["iou_threshold"])
        bee_count = len(nms_dets)
        print(f"=== NMS后保留 {bee_count} 个有效蜜蜂框 ===")
    else:
        print("检测结果格式不符合预期")

    print(f"=== 调试结束 | 最终蜜蜂数: {bee_count} ===")

    # 保存结果图像（绘制过滤后的有效框）
    result_image_path = os.path.join(RESULTS_FOLDER, f"result_{filename}")
    print(f"尝试保存结果图像到: {result_image_path}")
    image_saved = False

    try:
        img = cv2.imread(image_path)
        if img is None:
            raise Exception("无法读取原始图像")

        # 绘制NMS后的有效框（绿色）
        for det in nms_dets:
            x1, y1, x2, y2, conf, cls_id = det
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            # 绿色框（有效蜜蜂）+ 置信度文本
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"bee: {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imwrite(result_image_path, img)
        image_saved = True
        print("成功保存带检测框的结果图像（仅保留有效框）")
    except Exception as e:
        print(f"图像保存失败: {str(e)}")

    # 备用方案：保存原始图像
    if not image_saved:
        try:
            img = cv2.imread(image_path)
            if img is not None:
                cv2.imwrite(result_image_path, img)
                print("备用方案：成功保存原始图像")
                image_saved = True
        except Exception as e:
            print(f"备用方案失败: {str(e)}")

    # 生成结果文件
    csv_data, plot_path = generate_results(
        bee_timestamps=[0] * bee_count if bee_count > 0 else [],
        duration=0,
        filename=filename,
        is_video=False
    )

    return {
        "filename": filename,
        "csv_filename": os.path.basename(csv_data),
        "plot_filename": os.path.basename(plot_path),
        "result_image": f"result_{filename}" if image_saved else None,
        "detection_time": round(time.time() - start_time, 3),
        "duration": 0,
        "bee_count": bee_count,
        "processed_frames": 1,
        "file_type": "image",
        "error": None
    }


# 视频处理函数（同步优化）
def process_video(video_path, filename, start_time):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "无法打开视频文件"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = total_frames / fps if total_frames > 0 else 0
    keyframe_interval = max(1, int(fps // 2))

    bee_detections = []
    frame_count = 0
    processed_frames = 0

    print(f"开始处理视频: {filename} | 总帧数: {total_frames} | FPS: {fps:.2f} | 时长: {duration:.2f}秒")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % keyframe_interval == 0:
            results = model.predict(
                source=frame,
                conf=DETECTION_CONFIG["conf_threshold"],
                iou=DETECTION_CONFIG["iou_threshold"],
                imgsz=DETECTION_CONFIG["img_size"],
                verbose=False
            )

            frame_bees = 0
            if isinstance(results, list) and len(results) > 0 and isinstance(results[0], torch.Tensor):
                dets = results[0].cpu().numpy()
                filtered_dets = []

                # 过滤检测框
                for det in dets:
                    if len(det) >= 6:
                        x1, y1, x2, y2, conf, cls_id = det
                        cls_id = int(cls_id)
                        bbox_area = (x2 - x1) * (y2 - y1)

                        if (cls_id == DETECTION_CONFIG["bee_class_id"] and
                                conf >= DETECTION_CONFIG["conf_threshold"] and
                                DETECTION_CONFIG["min_bbox_area"] <= bbox_area <= DETECTION_CONFIG["max_bbox_area"]):
                            filtered_dets.append(det)

                # 应用NMS
                nms_dets = apply_nms(filtered_dets, DETECTION_CONFIG["iou_threshold"])
                frame_bees = len(nms_dets)

                # 记录检测时间点
                for _ in range(frame_bees):
                    bee_detections.append(frame_count / fps)

            processed_frames += 1
            print(f"处理帧 {frame_count}/{total_frames} | 本帧蜜蜂数: {frame_bees}")

        frame_count += 1

    cap.release()
    print(f"视频处理完成 | 总检测蜜蜂数: {len(bee_detections)} | 处理帧数: {processed_frames}")

    csv_data, plot_path = generate_results(bee_detections, duration, filename, is_video=True)

    return {
        "filename": filename,
        "csv_filename": os.path.basename(csv_data),
        "plot_filename": os.path.basename(plot_path),
        "detection_time": round(time.time() - start_time, 3),
        "duration": round(duration, 2),
        "bee_count": len(bee_detections),
        "processed_frames": processed_frames,
        "file_type": "video",
        "error": None
    }


# 生成结果文件函数（保持不变）
def generate_results(bee_timestamps, duration, filename, is_video=True):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.switch_backend('Agg')

    base_name = os.path.splitext(filename)[0]
    csv_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{base_name}.csv"
    csv_path = os.path.join(RESULTS_FOLDER, csv_filename)

    # 【修复数据逻辑】明确“检测到”和“未检测到”的数量
    bee_count = len(bee_timestamps)
    no_bee_count = 1 if bee_count == 0 else 0  # 非视频图固定为单样本，无蜜蜂则记1，有则记0

    if is_video and duration > 0:
        time_points = np.arange(0, duration, 1.0)
        detected = np.zeros(len(time_points))
        for ts in bee_timestamps:
            idx = int(min(ts, len(time_points) - 1))
            detected[idx] = 1
        for i in range(1, len(detected) - 1):
            if detected[i - 1] == 1 or detected[i + 1] == 1:
                detected[i] = 1
        df = pd.DataFrame({
            "timestamp_seconds": time_points,
            "detected": detected.astype(int),
            "formatted_time": [f"{int(t // 3600)}时{int((t % 3600) // 60)}分{int(t % 60)}秒" for t in time_points]
        })
    else:
        # 【修复图像数据】直接记录“检测到”和“未检测到”的数量
        df = pd.DataFrame({
            "detected_bee": [bee_count],
            "not_detected_bee": [no_bee_count]
        })

    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"已生成CSV结果: {csv_path}")

    plot_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{base_name}.png"
    plot_path = os.path.join(RESULTS_FOLDER, plot_filename)

    if is_video and duration > 0:
        fig = plt.figure(figsize=(12, 6))
        ax1 = plt.subplot(1, 2, 1)
        ax1.plot(time_points, detected, 'b-', linewidth=2, alpha=0.7, label='蜜蜂检测')
        ax1.fill_between(time_points, detected, alpha=0.3, color='blue')
        ax1.set_xlabel('时间（秒）', fontsize=10)
        ax1.set_ylabel('检测结果', fontsize=10)
        ax1.set_title(f'蜜蜂检测时间分布\n（视频：{filename}）', fontsize=12)
        ax1.set_yticks([0, 1])
        ax1.set_yticklabels(['无蜜蜂', '有蜜蜂'])
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2 = plt.subplot(1, 2, 2)
        total_seconds = len(time_points)
        bee_seconds = int(detected.sum())
        no_bee_seconds = total_seconds - bee_seconds

        if bee_seconds == 0:
            ax2.text(0.5, 0.5, '未检测到蜜蜂\n建议：\n1. 检查训练数据\n2. 降低检测阈值',
                     ha='center', va='center', fontsize=11,
                     bbox=dict(facecolor='yellow', alpha=0.5))
            ax2.axis('off')
        else:
            labels = ['有蜜蜂', '无蜜蜂']
            sizes = [bee_seconds, no_bee_seconds]
            colors = ['#ff9999', '#66b3ff']
            ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            ax2.axis('equal')
            ax2.set_title('检测时间比例', fontsize=12)

        plt.tight_layout()
    else:
        # 【优化图像图表】使用柱状图清晰展示数量
        plt.figure(figsize=(8, 5))
        categories = ['未检测到蜜蜂', '检测到蜜蜂']
        values = [no_bee_count, bee_count]
        colors = ['#ff6b6b' if v == 0 else '#4ecdc4' for v in values]  # 无蜜蜂红色，有蜜蜂绿色

        bars = plt.bar(categories, values, color=colors)
        plt.ylabel('数量', fontsize=12)
        plt.title(f'图片检测结果 - {filename}', fontsize=14)

        # 在柱子上标注具体数量
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2., bar.get_height() / 2.,
                     f'数量: {value}', ha='center', va='center', color='white', fontsize=16)

        plt.ylim(0, max(values) + 0.5)  # 调整y轴范围，避免文字溢出
        plt.grid(axis='y', alpha=0.3)

    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"已生成图表结果: {plot_path}")

    return csv_path, plot_path


# 检测接口（保持不变）
@app.route("/detect", methods=["POST"])
def detect():
    try:
        cleanup_folder(UPLOAD_FOLDER)
        cleanup_folder(RESULTS_FOLDER)

        if "file" not in request.files:
            return jsonify({"success": False, "error": "没有文件部分"})

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"success": False, "error": "未选择文件"})

        if model is None:
            return jsonify({"success": False, "error": "模型未加载，无法进行检测"})

        start_time = time.time()
        filename = secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        file_extension = filename.lower().split('.')[-1]
        is_video = file_extension in ['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv']
        is_image = file_extension in ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'webp']

        if not (is_video or is_image):
            return jsonify({"success": False, "error": "不支持的文件格式"})

        if is_video:
            result = process_video(file_path, filename, start_time)
        else:
            result = process_image(file_path, filename, start_time)

        result["api_time"] = round(time.time() - start_time, 3)
        result["success"] = True

        return jsonify(result)

    except Exception as e:
        print(f"发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})


# 下载接口（保持不变）
@app.route("/download_csv")
def download_csv():
    try:
        csv_files = [f for f in os.listdir(RESULTS_FOLDER) if f.endswith('.csv')]
        if not csv_files:
            return jsonify({"error": "没有可用的CSV文件"})
        latest_csv = max(csv_files, key=lambda f: os.path.getctime(os.path.join(RESULTS_FOLDER, f)))
        return send_file(os.path.join(RESULTS_FOLDER, latest_csv), as_attachment=True)
    except Exception as e:
        return jsonify({"error": f"下载CSV文件时出错: {str(e)}"})


@app.route("/download_plot")
def download_plot():
    try:
        plot_files = [f for f in os.listdir(RESULTS_FOLDER) if f.endswith('.png')]
        if not plot_files:
            return jsonify({"error": "没有可用的图表文件"})
        latest_plot = max(plot_files, key=lambda f: os.path.getctime(os.path.join(RESULTS_FOLDER, f)))
        return send_file(os.path.join(RESULTS_FOLDER, latest_plot), as_attachment=True)
    except Exception as e:
        return jsonify({"error": f"下载图表文件时出错: {str(e)}"})


@app.route("/download_result_image")
def download_result_image():
    try:
        image_files = [f for f in os.listdir(RESULTS_FOLDER) if f.startswith('result_')]
        if not image_files:
            return jsonify({"error": "没有可用的结果图像"})
        latest_image = max(image_files, key=lambda f: os.path.getctime(os.path.join(RESULTS_FOLDER, f)))
        return send_file(os.path.join(RESULTS_FOLDER, latest_image), as_attachment=True)
    except Exception as e:
        return jsonify({"error": f"下载结果图像时出错: {str(e)}"})


# 启动应用
if __name__ == "__main__":
    print("启动蜜蜂检测系统...")
    if model is None:
        print("警告: 模型未加载，检测功能将不可用")
    else:
        print("YOLOv8模型加载成功")
    app.run(host="0.0.0.0", port=5000, debug=True)
