import os
import yaml
import shutil
import glob
import warnings
import torch
import torch.serialization
from ultralytics.nn.tasks import DetectionModel

# 忽略FutureWarning警告
warnings.filterwarnings("ignore", category=FutureWarning)

# 确保DetectionModel可安全序列化
torch.serialization.add_safe_globals([DetectionModel])

# 设置离线训练环境变量
os.environ['YOLO_OFFLINE'] = '1'
os.environ['ULTRALYtics_OFFLINE'] = '1'
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'

# 设置matplotlib为Agg模式避免GUI问题
import matplotlib

matplotlib.use('Agg')

# 导入Ultralytics
from ultralytics import YOLO
import ultralytics

# 数据集路径
DATASET_PATH = r"F:\bee\Bee_Detection-main"


def fix_font_issue():
    """修复字体问题，适配新版PIL库"""
    try:
        plotting_path = os.path.join(os.path.dirname(ultralytics.__file__), 'yolo', 'utils', 'plotting.py')
        if os.path.exists(plotting_path):
            with open(plotting_path, 'r', encoding='utf-8') as f:
                content = f.read()
            if 'self.font.getsize(label)' in content:
                content = content.replace(
                    'w, h = self.font.getsize(label)  # text width, height',
                    'bbox = self.font.getbbox(label)  # text bbox (left, top, right, bottom)\n    w = bbox[2] - bbox[0]  # text width\n    h = bbox[3] - bbox[1]  # text height'
                )
                with open(plotting_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print("字体可视化逻辑已修复，适配新版PIL库")
    except Exception as e:
        print(f"修复字体逻辑时发生警告: {str(e)}")


def prepare_dataset():
    """准备数据集配置"""
    data_config = {
        'path': DATASET_PATH,
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'bee'},
        'nc': 1
    }
    with open('bee_dataset.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, allow_unicode=True)
    print("数据集配置文件已创建: bee_dataset.yaml")
    return 'bee_dataset.yaml'


def train_offline():
    """离线训练函数（修复参数错误）"""
    fix_font_issue()
    data_yaml = prepare_dataset()
    # 设置缓存目录 - 新增代码
    os.environ['YOLO_CACHE_DIR'] = './cache'  # 设置可写的缓存目录
    os.makedirs('./cache', exist_ok=True)
    print(f"缓存目录设置为: {os.path.abspath('./cache')}")
    # 检查模型文件
    if not os.path.exists('yolov8n.pt'):
        print("错误: 需要yolov8n.pt模型文件")
        print("请从 https://github.com/ultralytics/assets/releases 下载yolov8n.pt并放在当前目录")
        return False

    try:
        # 加载官方YOLOv8n模型
        model = YOLO('yolov8n.pt')

        # 模型冻结策略
        for param in model.model.model[:5].parameters():
            param.requires_grad = False
        for param in model.model.model[5:].parameters():
            param.requires_grad = True

        # 训练参数：移除不支持的save_period参数
        results = model.train(
            data=data_yaml,
            epochs=10,  # 先小轮次验证
            batch=4,
            imgsz=800,  # 提升分辨率，放大极小目标
            patience=10,
            # 移除save_period=2（旧版本不支持）
            device='0',
            project='bee_detection_final',
            name='yolov8n_bee_final',
            verbose=True,
            plots=True,
            # 数据增强参数
            augment=True,
            hsv_h=0.02,
            hsv_s=0.15,
            hsv_v=0.15,
            degrees=3.0,
            translate=0.03,
            scale=0.08,
            flipud=False,
            mosaic=0.5,
            mixup=False,
            cache=False,
            pretrained=True,
            # 优化器参数
            optimizer='AdamW',
            lr0=3e-5,
            cos_lr=True,
            weight_decay=5e-6,
            warmup_epochs=8,
            close_mosaic=10,
            dropout=0.03,
            val=True,
        )

        # 保存最佳模型
        result_dirs = glob.glob('bee_detection_final/yolov8n_bee_final*')
        if not result_dirs:
            print("错误: 未找到训练结果文件夹")
            return False

        latest_dir = max(result_dirs, key=os.path.getmtime)
        weights_dir = os.path.join(latest_dir, 'weights/')
        if os.path.exists(weights_dir):
            model_files = [f for f in os.listdir(weights_dir) if f.endswith('.pt')]
            if model_files:
                best_model = 'best.pt' if 'best.pt' in model_files else model_files[-1]
                best_model_path = os.path.join(weights_dir, best_model)
                os.makedirs('models', exist_ok=True)
                shutil.copy2(best_model_path, 'models/yolov8n_bee_trained.pt')
                print(f"训练完成！模型已保存: models/yolov8n_bee_trained.pt")
                return True

        print("训练完成但未找到模型文件")
        return False

    except Exception as e:
        print(f"训练错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("改进的离线训练模式（修复版）")
    print("=" * 50)
    torch.manual_seed(42)
    success = train_offline()
    if success:
        print("🎉 训练成功完成！")
    else:
        print("❌ 训练失败")
