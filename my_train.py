from pmsdnet.irsd import IRSDTrainer

if __name__ == "__main__":
    trainer = IRSDTrainer(overrides=dict(
        model="rtdetr-r18.yaml",
        data="",   # Dataset YAML
        epochs=200, imgsz=640, batch=16, device=0, amp=False,
        optimizer="AdamW", lr0=1e-4, weight_decay=1e-4,
        mosaic=0.5, mixup=0.5, close_mosaic=0,
        pretrained=False, val=False, patience=0,
    ))
    trainer.teacher_path = ""  # RT-DETR-R50 checkpoint
    trainer.train()
