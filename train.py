import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v10/yolov10n.yaml')
    # model.load('yolov8n.pt') # loading pretrain weights
    model.train(data='dataset/SODA/data.yaml',
                cache=False,
                imgsz=640,
                epochs=500,
                batch=16,
                close_mosaic=0,
                workers=8,
                # device='0',
                optimizer='SGD', # using SGD
                # patience=0, # close earlystop
                # resume=True, # resuming training from breakpoints
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/train',
                name='exp',
                )