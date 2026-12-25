"""Show the progress while μSAM2 starts: cells are segmented, and a hippo eats its way along the progress bar.

The launcher runs this script in its own process, because the animation would freeze while python loads the packages.
It reads lines with the progress and the current step from the standard input, and closes at the end of the input.
"""
import json
import math
import os
import random
import sys
import threading
import time

from qtpy import QtCore, QtGui, QtWidgets

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(ROOT, "logo.png")
HIPPO_PATH = os.path.join(ROOT, "hippo.json")
WIDTH, HEIGHT, IMAGE_HEIGHT = 680, 540, 400
BAR_TOP, BAR_MARGIN = IMAGE_HEIGHT + 64, 20
HIPPO_WIDTH, CHOMP_SECONDS = 100, 0.55
# The size of the drawing of the hippo, and the upper and lower edge of its mouth as (x, y) points.
HIPPO_SIZE = (274.4, 134.3)
UPPER_EDGE = [(0, 58), (10, 60.2), (24, 61.5), (40, 60.2), (53, 57), (58, 60), (62, 67), (64.6, 77)]
LOWER_EDGE = [(0, 102.6), (30, 102.4), (44, 99), (52, 95.5), (58, 91), (62, 85), (64.6, 77)]
LOGO_HEIGHT = 190
CELL_SECONDS = 1.5
TIP_SECONDS = 5
TIPS = [
    "Click on a cell and press S to segment it",
    "Drag a box around a cell and press S to segment it",
    "Scribble on a cell and press S to segment it",
    "Press C to commit an object",
    "Press T to switch between positive and negative points",
    "Press Shift + C to clear your annotations",
    "Drag an image into the window to open it",
]
COLORS = ["#4cc9a0", "#f4845f", "#8f7ae5", "#f7c548", "#4ea8de", "#ef6f9a", "#9bd15a"]
PROMPTS = ["point", "box", "scribble"]
PROMPT_COLOR = "#35e08a"


def draw_pointer(painter, position):
    """Draw a mouse pointer."""
    shape = [(0, 0), (0, 17), (4, 13.2), (6.8, 19.5), (9.6, 18.2), (6.9, 12.2), (12.2, 12.2)]
    painter.setPen(QtGui.QPen(QtGui.QColor("black"), 1))
    painter.setBrush(QtGui.QColor("white"))
    painter.drawPolygon(QtGui.QPolygonF([position + QtCore.QPointF(x, y) for x, y in shape]))


class Cell:
    """A cell with an irregular outline.

    Args:
        x: The horizontal position of the center.
        y: The vertical position of the center.
        radius: The mean radius.
        color: The color of the mask.
        prompt: The prompt that segments the cell: 'point', 'box' or 'scribble'.
        rng: The random number generator.
    """
    def __init__(self, x, y, radius, color, prompt, rng):
        self.center = QtCore.QPointF(x, y)
        self.radius = radius
        self.color = QtGui.QColor(color)
        self.prompt = prompt
        self.start = None
        stretch, rotation = rng.uniform(0.8, 1.2), rng.uniform(0, math.pi)
        waves = [(k, rng.uniform(0, 0.16 / k), rng.uniform(0, 2 * math.pi)) for k in (2, 3, 4, 5)]
        points = []
        for i in range(72):
            angle = 2 * math.pi * i / 72
            r = radius * (1 + sum(size * math.cos(k * angle + shift) for k, size, shift in waves))
            u, v = r * math.cos(angle) * stretch, r * math.sin(angle) / stretch
            points.append(QtCore.QPointF(
                x + u * math.cos(rotation) - v * math.sin(rotation), y + u * math.sin(rotation) + v * math.cos(rotation)
            ))
        self.outline = QtGui.QPainterPath()
        self.outline.addPolygon(QtGui.QPolygonF(points))
        self.outline.closeSubpath()
        self.click = QtCore.QPointF(x + rng.uniform(-0.2, 0.2) * radius, y + rng.uniform(-0.2, 0.2) * radius)
        self.brightness = rng.randint(95, 140)
        self.box = self.outline.boundingRect().adjusted(-5, -5, 5, 5)
        # The brushstroke goes along the longer side of the cell.
        self.stroke = []
        for i in range(41):
            u = (i / 40 - 0.5) * 1.15 * radius * max(stretch, 1 / stretch)
            v = 0.24 * radius * math.sin(3 * math.pi * i / 40)
            angle = rotation if stretch > 1 else rotation + math.pi / 2
            self.stroke.append(QtCore.QPointF(
                x + u * math.cos(angle) - v * math.sin(angle), y + u * math.sin(angle) + v * math.cos(angle)
            ))

    def draw(self, painter):
        """Draw the cell as it looks in the microscope."""
        gradient = QtGui.QRadialGradient(self.center, self.radius * 1.3)
        gradient.setColorAt(0, QtGui.QColor(*[self.brightness] * 3))
        gradient.setColorAt(1, QtGui.QColor(*[self.brightness - 45] * 3))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawPath(self.outline)

    def draw_segmentation(self, painter, now):
        """Draw the prompt and then the mask, which grows from the center."""
        if self.start is None:
            return
        age = min((now - self.start) / CELL_SECONDS, 1)
        # The prompt takes the first 60% of the time. It starts and ends slowly, like a hand movement.
        drawn = min(age / 0.6, 1)
        drawn = drawn * drawn * (3 - 2 * drawn)
        grown = max(age - 0.6, 0) / 0.4
        if grown > 0:
            size = self.radius * 2.2 * grown
            circle = QtGui.QPainterPath()
            circle.addEllipse(self.center, size, size)
            fill = QtGui.QColor(self.color)
            fill.setAlpha(150)
            painter.setPen(QtGui.QPen(self.color, 2))
            painter.setBrush(fill)
            painter.drawPath(self.outline.intersected(circle) if grown < 1 else self.outline)
        painter.setOpacity(1 - 0.5 * grown)
        getattr(self, f"draw_{self.prompt}")(painter, drawn)
        painter.setOpacity(1)

    def draw_point(self, painter, drawn):
        """Draw a pointer that clicks on the cell, and the point."""
        if drawn > 0.6:
            size = 6 * min((drawn - 0.6) / 0.2, 1)
            painter.setPen(QtGui.QPen(QtGui.QColor("white"), 1.5))
            painter.setBrush(QtGui.QColor("#2e9e6b"))
            painter.drawEllipse(self.click, size, size)
            size /= 2
            painter.drawLine(self.click - QtCore.QPointF(size, 0), self.click + QtCore.QPointF(size, 0))
            painter.drawLine(self.click - QtCore.QPointF(0, size), self.click + QtCore.QPointF(0, size))
        if drawn < 1:
            distance = self.radius * max(1 - drawn / 0.6, 0)
            draw_pointer(painter, self.click + QtCore.QPointF(distance, distance))

    def draw_box(self, painter, drawn):
        """Draw a box that a pointer drags open."""
        size = self.box.size() * drawn
        painter.setPen(QtGui.QPen(QtGui.QColor(PROMPT_COLOR), 2))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(QtCore.QRectF(self.box.topLeft(), size))
        if drawn < 1:
            draw_pointer(painter, self.box.topLeft() + QtCore.QPointF(size.width(), size.height()))

    def draw_scribble(self, painter, drawn):
        """Draw a brushstroke that follows the brush."""
        points = self.stroke[:max(round(drawn * len(self.stroke)), 2)]
        painter.setPen(QtGui.QPen(
            QtGui.QColor(PROMPT_COLOR), 6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin
        ))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawPolyline(QtGui.QPolygonF(points))
        if drawn < 1:
            painter.setPen(QtGui.QPen(QtGui.QColor("white"), 1.5))
            painter.drawEllipse(points[-1], 7, 7)


def draw_point_symbol(painter, center, radius, color, positive=True):
    """Draw a positive or negative point as in the logo."""
    painter.setPen(QtGui.QPen(QtGui.QColor("#fbf3e9"), 0.22 * radius))
    painter.setBrush(QtGui.QColor(color))
    painter.drawEllipse(center, radius, radius)
    painter.setPen(QtGui.QPen(QtGui.QColor("#fbf3e9"), 0.28 * radius))
    size = 0.45 * radius
    painter.drawLine(center - QtCore.QPointF(size, 0), center + QtCore.QPointF(size, 0))
    if positive:
        painter.drawLine(center - QtCore.QPointF(0, size), center + QtCore.QPointF(0, size))


def interpolate(edge, x):
    """Get the height of an edge at the given position."""
    for (x0, y0), (x1, y1) in zip(edge, edge[1:]):
        if x < x1:
            return y0 + (y1 - y0) * max(x - x0, 0) / (x1 - x0)
    return edge[-1][1]


def smooth_step(value):
    value = min(max(value, 0), 1)
    return value * value * (3 - 2 * value)


def close_mouth(x, y, closed):
    """Move a point of the hippo for a mouth that is open (0), closed (1) or in between."""
    upper, lower = interpolate(UPPER_EDGE, x), interpolate(LOWER_EDGE, x)
    # The edges meet closer to the upper one, because mostly the lower jaw moves.
    middle = upper + 0.3 * (lower - upper)
    if upper <= y <= lower:
        return y + closed * (middle - y)
    # The outside of the jaws moves with the edge, and less and less towards the neck.
    if y > lower:
        weight = min((y - lower) / 15, 1)
        edge, outside = middle - lower, -29 * smooth_step((88 - x) / 50)
    else:
        weight = min((upper - y) / 35, 1)
        edge, outside = middle - upper, 11 * smooth_step((78 - x) / 55)
    return y + closed * ((1 - weight) * edge + weight * outside)


class Hippo:
    """A hippo that walks along the progress bar and eats the points on its way."""
    def __init__(self):
        with open(HIPPO_PATH, encoding="utf-8") as f:
            self.parts = json.load(f)
        self.scale = HIPPO_WIDTH / HIPPO_SIZE[0]
        self.start = BAR_MARGIN + HIPPO_WIDTH
        self.end = WIDTH - BAR_MARGIN
        self.food = [self.start + 30 + i * 36 for i in range(int((self.end - self.start - 30) / 36) + 1)]

    def get_front(self, progress):
        """Get the position of the mouth."""
        return self.start + (self.end - self.start) * progress

    def draw_part(self, painter, name, color, closed=0):
        """Draw a part of the hippo."""
        painter.setBrush(QtGui.QColor(color))
        painter.drawPolygon(QtGui.QPolygonF([
            QtCore.QPointF(x, close_mouth(x, y, closed)) for x, y in self.parts[name]
        ]))

    def draw_tooth(self, painter, name, edge, closed):
        """Draw a tooth, which moves with its jaw."""
        x, _ = self.parts[name][0]
        y = interpolate(edge, x)
        painter.save()
        painter.translate(0, close_mouth(x, y, closed) - y)
        self.draw_part(painter, name, "#fbf3e9")
        painter.restore()

    def draw(self, painter, progress, now):
        """Draw the food that is left, and the hippo."""
        front = self.get_front(progress)
        closed = 0.94 * (1 - math.cos(2 * math.pi * now / CHOMP_SECONDS)) / 2
        mouth = BAR_TOP - (HIPPO_SIZE[1] - 78) * self.scale
        # The food disappears in the mouth.
        for x in self.food:
            size = min((x - front + 18) / 12, 1)
            if size > 0:
                draw_point_symbol(painter, QtCore.QPointF(x, mouth), 7 * size, "#4b9e80")

        painter.save()
        # The drawing looks to the left.
        painter.translate(front, BAR_TOP + 1)
        painter.scale(-self.scale, self.scale)
        painter.translate(HIPPO_SIZE[0] / 2, -4 * closed)
        painter.rotate(-1.5 * closed)
        painter.translate(-HIPPO_SIZE[0] / 2, -HIPPO_SIZE[1])
        painter.setPen(QtCore.Qt.NoPen)
        self.draw_tooth(painter, "upper_tooth", UPPER_EDGE, closed)
        self.draw_tooth(painter, "lower_tooth", LOWER_EDGE, closed)
        # The light border separates the hippo from the dark background.
        painter.setPen(QtGui.QPen(
            QtGui.QColor("#fbf3e9"), 8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin
        ))
        self.draw_part(painter, "tail", "#5b4c99")
        self.draw_part(painter, "body", "#5b4c99", closed)
        painter.setPen(QtCore.Qt.NoPen)
        self.draw_part(painter, "mouth", "#241d47", closed)
        # The tail is a 2, which is mirrored in the drawing so that it can be read here.
        self.draw_part(painter, "tail", "#5b4c99")
        self.draw_part(painter, "body", "#5b4c99", closed)
        self.draw_part(painter, "nostril", "#241d47", closed)
        self.draw_part(painter, "eye", "#241d47", closed)
        center = QtCore.QPointF(192, 14 - 8 * closed)
        draw_point_symbol(painter, center, 13, "#ea7b5a", positive=False)
        painter.restore()


def create_cells(rng):
    """Place cells around the logo so that they do not overlap."""
    cells = []
    prompts = rng.sample(PROMPTS, len(PROMPTS))
    for _ in range(4000):
        radius = rng.uniform(25, 37)
        x, y = rng.uniform(48, WIDTH - 48), rng.uniform(46, IMAGE_HEIGHT - 46)
        if math.hypot((x - WIDTH / 2) / (155 + radius), (y - IMAGE_HEIGHT / 2) / (112 + radius)) < 1:
            continue
        if all(math.hypot(x - c.center.x(), y - c.center.y()) > 1.22 * (radius + c.radius) for c in cells):
            i = len(cells)
            cells.append(Cell(x, y, radius, COLORS[i % len(COLORS)], prompts[i % len(prompts)], rng))
    return cells


class Splash(QtWidgets.QWidget):
    """The splash screen."""
    def __init__(self):
        flags = QtCore.Qt.SplashScreen | QtCore.Qt.FramelessWindowHint | QtCore.Qt.WindowStaysOnTopHint
        # The window of the annotator only gets the focus if the splash screen does not take it.
        super().__init__(None, flags | QtCore.Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.setWindowTitle("μSAM2")
        self.setFixedSize(WIDTH, HEIGHT)

        rng = random.Random()
        self.cells = create_cells(rng)
        self.tips = rng.sample(TIPS, len(TIPS))
        self.background = self.draw_background(rng)
        self.hippo = Hippo()
        self.target, self.progress, self.step = 0, 0, "Starting"
        self.start = self.last = time.monotonic()
        self.end = None

    def draw_background(self, rng):
        """Draw everything that does not change."""
        ratio = self.devicePixelRatioF()
        pixmap = QtGui.QPixmap(round(WIDTH * ratio), round(HEIGHT * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        card = QtGui.QPainterPath()
        card.addRoundedRect(QtCore.QRectF(0, 0, WIDTH, HEIGHT), 14, 14)
        painter.setClipPath(card)
        painter.fillRect(0, 0, WIDTH, HEIGHT, QtGui.QColor("#30323a"))
        for cell in self.cells:
            cell.draw(painter)
        painter.setPen(QtCore.Qt.NoPen)
        for _ in range(9000):
            painter.setBrush(QtGui.QColor(*[rng.choice((0, 255))] * 3, rng.randint(6, 22)))
            painter.drawRect(QtCore.QRectF(rng.uniform(0, WIDTH), rng.uniform(0, IMAGE_HEIGHT), 1.5, 1.5))
        painter.fillRect(0, IMAGE_HEIGHT, WIDTH, HEIGHT - IMAGE_HEIGHT, QtGui.QColor("#1b1d26"))

        logo = QtGui.QPixmap(LOGO_PATH)
        if not logo.isNull():
            logo = logo.scaledToHeight(round(LOGO_HEIGHT * ratio), QtCore.Qt.SmoothTransformation)
            logo.setDevicePixelRatio(ratio)
            position = QtCore.QPointF((WIDTH - logo.width() / ratio) / 2, (IMAGE_HEIGHT - LOGO_HEIGHT) / 2)
            painter.drawPixmap(position, logo)
        painter.end()
        return pixmap

    def get_font(self, pixels):
        font = QtGui.QFont(self.font())
        font.setPixelSize(pixels)
        font.setStyleStrategy(QtGui.QFont.NoSubpixelAntialias)
        return font

    def advance(self):
        """Move the progress closer to its target, and start to segment the cells that it has reached."""
        now = time.monotonic()
        elapsed, self.last = now - self.last, now
        if self.end is not None:
            self.target = 1
            if now - self.end > 0.4:
                QtWidgets.QApplication.quit()
        speed = 10 if self.end is not None else 2.5
        self.progress += (self.target - self.progress) * min(speed * elapsed, 1)
        for i, cell in enumerate(self.cells):
            if cell.start is None and self.progress > 0.96 * (i + 0.5) / len(self.cells):
                cell.start = now
        self.update()

    def paintEvent(self, event):
        now = time.monotonic()
        painter = QtGui.QPainter(self)
        painter.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        painter.drawPixmap(0, 0, self.background)
        painter.setClipRect(0, 0, WIDTH, IMAGE_HEIGHT)
        for cell in self.cells:
            cell.draw_segmentation(painter, now)
        painter.setClipping(False)

        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("#3a3d4a"))
        painter.drawRoundedRect(QtCore.QRectF(BAR_MARGIN, BAR_TOP, WIDTH - 2 * BAR_MARGIN, 8), 4, 4)
        painter.setBrush(QtGui.QColor("#4cc9a0"))
        width = self.hippo.get_front(self.progress) - BAR_MARGIN
        painter.drawRoundedRect(QtCore.QRectF(BAR_MARGIN, BAR_TOP, width, 8), 4, 4)
        self.hippo.draw(painter, self.progress, now)

        row = QtCore.QRectF(BAR_MARGIN, BAR_TOP + 16, WIDTH - 2 * BAR_MARGIN, 22)
        painter.setPen(QtGui.QColor("white"))
        painter.setFont(self.get_font(14))
        painter.drawText(row, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, f"{self.step} ...")
        painter.drawText(row, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{100 * self.progress:.0f}%")
        tip = self.tips[int((now - self.start) / TIP_SECONDS) % len(self.tips)]
        painter.setPen(QtGui.QColor("#a9adbd"))
        painter.setFont(self.get_font(13))
        painter.drawText(row.translated(0, 24), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, f"Tip: {tip}")

    def mousePressEvent(self, event):
        self.hide()


def read_progress(splash):
    """Read the progress and the step from the launcher until it closes the input or stops."""
    try:
        for line in sys.stdin:
            progress, step = line.strip().split(" ", 1)
            splash.target, splash.step = float(progress), step
    finally:
        # Also close the splash screen if something goes wrong.
        splash.end = time.monotonic()


def main():
    app = QtWidgets.QApplication(["μSAM2"])
    app.setDesktopFileName("uSAM2")
    # The start screen has its own icon in the Dock of macOS.
    app.setWindowIcon(QtGui.QIcon(LOGO_PATH))
    splash = Splash()
    splash.move(app.primaryScreen().availableGeometry().center() - splash.rect().center())
    splash.show()
    threading.Thread(target=read_progress, args=(splash,), daemon=True).start()
    timer = QtCore.QTimer()
    timer.timeout.connect(splash.advance)
    timer.start(33)
    app.exec_()
    # The thread can still wait for input.
    os._exit(0)


if __name__ == "__main__":
    main()
