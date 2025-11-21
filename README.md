### tampil realtime dari index 2 (DV20) (webcam)
```bash
python3 yolo11_realtime.py --source 2 --model yolo11n.pt --show
```

### atau pakai /dev/video2 path
```bash
python3 yolo11_realtime.py --source /dev/video2 --model yolo11n.pt --show
```

### simpan output ke file
```bash
python3 yolo11_realtime.py --source 2 --model yolo11n.pt --save output.mp4
```

### yolo_cam.py
```bash
python3 yolo_cam.py --model yolo11n.pt --cam 2
```
