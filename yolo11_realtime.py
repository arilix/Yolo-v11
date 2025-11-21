import argparse
import time
import signal
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO
import numpy as np

STOP = False
def sigint_handler(sig, frame):
    global STOP
    STOP = True
signal.signal(signal.SIGINT, sigint_handler)

def parse_args():
    p = argparse.ArgumentParser(description="YOLO11 realtime (Ultralytics) - tampilkan + opsional simpan")
    p.add_argument("--source", "-s", default=0, help="Sumber video: indeks (0,1,2...), path (/dev/video2 atau file), atau URL RTSP")
    p.add_argument("--model", "-m", default="yolo11n.pt", help="File model atau nama hub (contoh: yolo11n.pt)")
    p.add_argument("--device", "-d", default="cpu", help="Perangkat: cpu atau 0 (indeks GPU)")
    p.add_argument("--imgsz", type=int, default=640, help="ukuran gambar inferensi (px), contoh: 320/640")
    p.add_argument("--conf", type=float, default=0.25, help="kepercayaan minimum")
    p.add_argument("--show", action="store_true", help="Tampilkan jendela (cv2.imshow)")
    p.add_argument("--save", nargs='?', const="output.mp4", help="Simpan output ke file. Opsional berikan nama file")
    p.add_argument("--classes", type=str, default=None, help="Indeks kelas yang dipisahkan koma untuk disimpan (contoh: '0,2')")
    p.add_argument("--fps", type=float, default=20.0, help="FPS video output saat menyimpan (default 20)")
    return p.parse_args()

def to_int_if_possible(x):
    try:
        return int(x)
    except Exception:
        return x

def main():
    args = parse_args()

    source = to_int_if_possible(args.source) if isinstance(args.source, str) else args.source

    classes = None
    if args.classes:
        classes = [int(c) for c in args.classes.split(",") if c.strip()!='']

    print(f"[INFO] Memuat model: {args.model} (device={args.device})")
    model = YOLO(args.model)
    try:
        model.to(args.device)
    except Exception:
        pass

    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        print(f"[ERROR] Tidak dapat membuka sumber: {source}")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.imgsz
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.imgsz
    print(f"[INFO] Sumber terbuka: {source} | resolusi {width}x{height}")

    writer = None
    if args.save:
        out_path = Path(args.save)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (width, height))
        print(f"[INFO] Menyimpan output ke: {out_path}")

    frame_count = 0
    t0 = time.time()
    while not STOP:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Akhir stream atau gagal membaca")
            break

        frame_count += 1

        results = model(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, stream=True)

        annotated = frame.copy()
        total_dets = 0
        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                conf = float(b.conf[0].cpu().numpy())
                cls_id = int(b.cls[0].cpu().numpy())
                if classes is not None and cls_id not in classes:
                    continue
                total_dets += 1
                name = res.names.get(cls_id, str(cls_id)) if hasattr(res, "names") else str(cls_id)
                label = f"{name} {conf:.2f}"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                ((tw, th), _) = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1 - int(1.5*th)), (x1 + tw, y1), (0,255,0), -1)
                cv2.putText(annotated, label, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)

        elapsed = time.time() - t0
        fps = frame_count / elapsed if elapsed > 0 else 0.0
        cv2.putText(annotated, f"FPS {fps:.1f} | Dets {total_dets}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        if args.show:
            cv2.imshow("YOLO11 Realtime", annotated)
            key = cv2.waitKey(1)
            if key == ord('q'):
                print("[INFO] 'q' ditekan. Keluar.")
                break

        if writer is not None:
            writer.write(annotated)

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print("[INFO] Selesai. Keluar dengan bersih.")

if __name__ == "__main__":
    main()
