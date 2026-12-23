import os, sys, json, time, threading, queue, traceback
from pathlib import Path
from urllib.parse import quote
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import cv2
from cv.pipeline import CameraConfig, FramePipeline
from cv.zones import Zone
from cv.overlay import draw_overlay
from cv.config import load_config, setup_logging, set_seed
from cv.detector import Detector

os.chdir(Path(__file__).resolve().parent)
out = Path("out") / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True, exist_ok=True)
setup_logging("INFO", out / "decisions.jsonl")
modes = ["ppe_always", "ppe_in_zone", "zone_only"]
labels = ["СИЗ во всём кадре", "СИЗ в зоне", "Вход в зону"]
items = dict(
    helmet="каска", vest="жилет", boots="обувь", gloves="перчатки", goggles="очки"
)
zonefile = Path("zone.json")
points = (
    json.loads(zonefile.read_text())
    if zonefile.exists()
    else [[0.08, 0.28], [0.92, 0.28], [0.96, 1], [0.04, 1]]
)
mode = 1
source = ("demo.mp4", False, 0)
pending = None
paused = False
images = queue.Queue(1)
messages = queue.SimpleQueue()
count = 0


def worker():
    global paused
    import torch

    cfg = load_config()
    set_seed(cfg["system"]["seed"])
    if not torch.cuda.is_available():
        cfg["models"].update(device="cpu", half=False)
    previous = None
    cap = None
    while True:
        current = source
        path, live, number = current
        if current != previous:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(
                path,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    5000,
                ],
            )
            previous = current
            if not cap.isOpened():
                messages.put("Нет соединения. Проверьте источник и выберите его снова.")
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            pipeline = FramePipeline(
                cfg, Detector(cfg), CameraConfig(1, "Video", modes[mode])
            )
            start = time.time()
            seq = 0
            prev = time.monotonic()
            measured = 0
            if live:
                latest = queue.Queue(1)

                def grab(c, q, key):
                    try:
                        while source == key:
                            ok, img = c.read()
                            if not q.empty():
                                try:
                                    q.get_nowait()
                                except queue.Empty:
                                    pass
                            q.put(img if ok else None)
                            if not ok:
                                break
                    finally:
                        c.release()

                threading.Thread(
                    target=grab, args=(cap, latest, current), daemon=True
                ).start()
                cap = None
        if (
            (not live and (not cap or not cap.isOpened()))
            or (live and cap is not None)
            or paused
        ):
            time.sleep(0.05)
            continue
        tick = time.monotonic()
        if live:
            try:
                frame = latest.get(timeout=0.3)
            except queue.Empty:
                continue
            ts = time.time()
        else:
            ok, frame = cap.read()
            if not ok:
                frame = None
            ts = start + seq / fps
        if frame is None:
            paused = True
            messages.put(
                "Поток прерван"
                if live
                else "Запись завершена. Нажмите «Демо» для повтора."
            )
            continue
        seq += 1
        m = mode
        zones = [] if m == 0 else [Zone(1, "ZONE", tuple(map(tuple, points)), modes[m])]
        pipeline.set_camera(CameraConfig(1, "Video", modes[m], zones))
        result = pipeline.process(frame, ts)
        img = draw_overlay(frame, zones, result)
        for p in result.persons:
            x, y, r, b = map(int, p.bbox)
            alarm = p.track_id in result.violating_tracks
            color = (65, 65, 245) if alarm else (205, 210, 50)
            verdict = (
                "NO " + ", ".join(p.missing)
                if p.missing
                else "IN ZONE" if alarm else "TRACK"
            )
            cv2.rectangle(img, (x, y), (r, b), color, 3)
            cv2.putText(
                img,
                f"#{p.track_id} {verdict}",
                (max(0, x), max(20, b - 10)),
                0,
                0.65,
                color,
                2,
            )
        for event in result.events:
            dest = out / (event["event_id"] + ".jpg")
            cv2.imencode(".jpg", img)[1].tofile(str(dest))
            event["snapshot_key"] = dest.name
            if not live:
                event["video_sec"] = round(ts - start, 2)
            with (out / "events.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(event, ensure_ascii=False), file=f)
            messages.put(event)
        now = time.monotonic()
        measured = 0.9 * measured + 0.1 / max(0.001, now - prev)
        prev = now
        text = f'{"Камера" if live else Path(path).name}    •    Людей {len(result.persons)}    •    В зоне {sum(map(len,result.in_zone.values()))}    •    {measured:.1f} кадр/с'
        if "verify" in sys.argv and seq == 12:
            print("Verified", frame.shape, seq, round(measured, 1), flush=True)
            messages.put("done")
            return
        if not images.full():
            images.put((Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), text))
        if not live:
            time.sleep(max(0, 1 / fps - (time.monotonic() - tick)))


def safe_worker():
    try:
        worker()
    except Exception:
        with (out / "error.txt").open("w", encoding="utf8") as f:
            traceback.print_exc(file=f)
        messages.put("Ошибка анализа. Откройте результаты и посмотрите error.txt.")


def select(path, live=False):
    global source, paused, pending
    if path:
        cancel()
        pending = None
        paused = False
        source = (path, live, source[2] + 1)
        status.set("Загрузка источника…")


def camera():
    if Path("camera.dpapi").exists():
        from hik import address

        try:
            return select(address(), True)
        except OSError:
            pass
    host = simpledialog.askstring("Hikvision", "IP камеры", initialvalue="192.168.1.64")
    if not host:
        return
    login = simpledialog.askstring("Hikvision", "Логин", initialvalue="admin")
    if not login:
        return
    pw = simpledialog.askstring("Hikvision", "Пароль", show="*")
    if pw:
        select(
            f'rtsp://{quote(login,safe="")}:{quote(pw,safe="")}@{host}:554/Streaming/Channels/101',
            True,
        )


def switch(i):
    global mode
    mode = i
    for j, btn in enumerate(tabs):
        btn.config(bg="#14715e" if j == i else "#273945")


def edit():
    global pending, paused, points
    if pending is None:
        if not hasattr(canvas, "photo"):
            return
        paused = True
        pending = []
        info.set("Щёлкните по углам зоны и нажмите «Сохранить». Esc — отмена.")
        editbtn.config(text="Сохранить")
        return
    try:
        Zone(1, "ZONE", tuple(pending)).to_pixels(1000, 1000)
    except ValueError:
        messagebox.showwarning(
            "Зона", "Нужно минимум три точки без пересечения сторон. Esc — отмена."
        )
        return
    points = pending
    zonefile.write_text(json.dumps(points))
    if mode == 0:
        switch(1)
    cancel()


def cancel(*args):
    global pending, paused
    pending = None
    paused = False
    canvas.delete("poly")
    editbtn.config(text="Рисовать зону")
    info.set("Зона проверяется по положению ног. Вход подтверждается через 3 секунды.")


def click(e):
    if pending is None:
        return
    x, y, w, h = canvas.bounds
    if not (x <= e.x <= x + w and y <= e.y <= y + h):
        return
    pending.append(((e.x - x) / w, (e.y - y) / h))
    canvas.create_oval(e.x - 4, e.y - 4, e.x + 4, e.y + 4, fill="#fadd61", tags="poly")
    if len(pending) > 1:
        canvas.create_line(
            *[v for a, b in pending for v in (x + a * w, y + b * h)],
            width=3,
            fill="#fadd61",
            tags="poly",
        )


def refresh():
    global count
    if pending is None and not images.empty():
        image, text = images.get()
        w, h = canvas.winfo_width(), canvas.winfo_height()
        image.thumbnail((max(w, 1), max(h, 1)))
        x, y = (w - image.width) // 2, (h - image.height) // 2
        canvas.bounds = x, y, image.width, image.height
        canvas.photo = ImageTk.PhotoImage(image)
        canvas.delete("frame")
        canvas.create_image(x, y, image=canvas.photo, anchor="nw", tags="frame")
        status.set(text)
        if "smoke" in sys.argv and count:
            root.after(200, root.destroy)
    while not messages.empty():
        event = messages.get()
        if event == "done":
            root.after(100, root.destroy)
        elif isinstance(event, str):
            status.set(event)
        else:
            count += 1
            reason = ", ".join(items[i] for i in event["missing"])
            info.set(
                f'Событий {count}   •   Человек №{event["track_id"]}   •   '
                + ("Отсутствуют СИЗ — " + reason if reason else "Вход в зону")
            )
    root.after(25, refresh)


root = tk.Tk()
root.title("Контроль СИЗ и опасных зон")
root.geometry("1120x720")
root.minsize(920, 540)
root.configure(bg="#12202b")


def row():
    r = tk.Frame(root, bg="#12202b")
    r.pack(fill="x", padx=14, pady=5)
    return r


def button(r, title, action):
    b = tk.Button(
        r,
        text=title,
        command=action,
        bg="#273945",
        fg="white",
        font=("Segoe UI", 11),
        relief="flat",
        padx=14,
        pady=6,
        cursor="hand2",
    )
    b.pack(side="left", padx=3)
    return b


bar = row()
tk.Label(
    bar, text="КОНТРОЛЬ СИЗ", fg="#60e1bc", bg="#12202b", font=("Segoe UI", 15, "bold")
).pack(side="left", padx=16)
button(bar, "Демо", lambda: select("demo.mp4"))
button(bar, "Открыть видео", lambda: select(filedialog.askopenfilename()))
button(bar, "Hikvision", camera)
button(bar, "Результаты", lambda: os.startfile(out.resolve()))
tools = row()
tabs = [button(tools, t, lambda i=i: switch(i)) for i, t in enumerate(labels)]
switch(mode)
editbtn = button(tools, "Рисовать зону", edit)
button(tools, "Отмена", cancel)
status = tk.StringVar(value="Загрузка YOLO26n…")
info = tk.StringVar(
    value="Зона проверяется по положению ног. Вход подтверждается через 3 секунды."
)
for var, color in [(info, "#ffda80"), (status, "#eef6ff")]:
    tk.Label(
        root,
        textvariable=var,
        anchor="w",
        font=("Segoe UI", 12),
        bg="#12202b",
        fg=color,
    ).pack(side="bottom", fill="x", padx=20, pady=4)
canvas = tk.Canvas(root, bg="#091218", highlightthickness=0)
canvas.pack(expand=True, fill="both", padx=16, pady=6)
canvas.bind("<Button-1>", click)
root.bind("<Escape>", cancel)
threading.Thread(target=safe_worker, daemon=True).start()
root.after(40, refresh)
if "hik" in sys.argv:
    camera()
if "verify" in sys.argv:
    root.after(65000, root.destroy)
root.mainloop()
